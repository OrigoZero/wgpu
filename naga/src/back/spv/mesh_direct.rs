//! Mesh shader outputs written where they go.
//!
//! A mesh entry point states its outputs in a workgroup variable
//! ([`MeshStageInfo::output_variable`]): what the workgroup holds there when it
//! ends is what it outputs. The writer stages that variable in workgroup
//! memory and copies it to the stage's output variables after a barrier,
//! which writes every output byte twice and reads it once. When the entry
//! point only ever writes the variable in a shape that maps onto the outputs
//! one to one, [`plan`] answers a [`DirectPlan`] and every write goes straight
//! to the output it names. That holds when:
//!
//! - nothing reads the variable, and no function other than the entry point
//!   names it;
//! - every write is a store to one member of one vertex or primitive
//!   (`out.vertices[i].member = value`), or to one of the two counts;
//! - every count store sits in a top-level statement of the entry point's body
//!   before the first one holding a vertex or primitive store, and none of
//!   those statements returns or discards, so that statement runs in uniform
//!   control flow: the writer sets the stage's output counts
//!   (`OpSetMeshOutputsEXT`) right before it, after a workgroup barrier, from
//!   what the counts hold then;
//! - workgroup memory is not zero-initialized: zeroing gives a vertex or
//!   primitive member nothing writes a value of its own.
//!
//! [`MeshStageInfo::output_variable`]: crate::MeshStageInfo::output_variable

use crate::arena::Handle;

/// How a mesh entry point's writes to its output variable reach the stage's
/// outputs directly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectPlan {
    /// The index, in the entry point's body, of the top-level statement the
    /// output counts are set before: the first holding a vertex or primitive
    /// store.
    pub set_counts_before: usize,
    /// The output variable's member indices.
    pub vertices: u32,
    pub primitives: u32,
    pub vertex_count: u32,
    pub primitive_count: u32,
}

/// What one pointer into the output variable names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputPlace {
    /// The vertex count or the primitive count: the output variable's member
    /// at this index.
    Count(u32),
    /// Member `field` of an element of the vertex array (`primitive` false)
    /// or of the primitive array.
    Field { primitive: bool, field: u32 },
}

/// The place `pointer` names in `output`, the entry point's output variable:
/// `None` when it is rooted elsewhere, `Some(None)` when it is rooted at the
/// output variable in a shape other than a count or a vertex or primitive
/// member.
pub fn place_of(
    function: &crate::Function,
    plan: &DirectPlan,
    output: Handle<crate::GlobalVariable>,
    pointer: Handle<crate::Expression>,
) -> Option<Option<OutputPlace>> {
    use crate::Expression as E;
    // From the pointer back to its root: each step's constant index, or
    // `None` for a dynamic one.
    let mut steps = arrayvec::ArrayVec::<Option<u32>, 3>::new();
    let mut at = pointer;
    loop {
        let (base, step) = match function.expressions[at] {
            E::GlobalVariable(handle) => {
                if handle != output {
                    return None;
                }
                break;
            }
            E::Access { base, .. } => (base, None),
            E::AccessIndex { base, index } => (base, Some(index)),
            _ => return None,
        };
        if steps.try_push(step).is_err() {
            return rooted_at(function, base, output).then_some(None);
        }
        at = base;
    }
    steps.reverse();
    Some(match *steps.as_slice() {
        [Some(m)] if m == plan.vertex_count || m == plan.primitive_count => Some(OutputPlace::Count(m)),
        [Some(m), _, Some(field)] if m == plan.vertices || m == plan.primitives => {
            Some(OutputPlace::Field { primitive: m == plan.primitives, field })
        }
        _ => None,
    })
}

/// Whether `pointer` is rooted at `output`, through any accesses.
fn rooted_at(function: &crate::Function, mut pointer: Handle<crate::Expression>, output: Handle<crate::GlobalVariable>) -> bool {
    use crate::Expression as E;
    loop {
        match function.expressions[pointer] {
            E::GlobalVariable(handle) => return handle == output,
            E::Access { base, .. } | E::AccessIndex { base, .. } => pointer = base,
            _ => return false,
        }
    }
}

/// What a statement, with every statement inside it, holds.
#[derive(Clone, Copy, Debug, Default)]
struct Holds {
    field_stores: bool,
    count_stores: bool,
    exits: bool,
    /// A use of the output variable the plan cannot write directly.
    refused: bool,
}

impl Holds {
    fn merge(&mut self, other: Holds) {
        self.field_stores |= other.field_stores;
        self.count_stores |= other.count_stores;
        self.exits |= other.exits;
        self.refused |= other.refused;
    }
}

fn holds_block(block: &crate::Block, function: &crate::Function, plan: &DirectPlan, output: Handle<crate::GlobalVariable>) -> Holds {
    let mut h = Holds::default();
    for statement in block.iter() {
        h.merge(holds(statement, function, plan, output));
    }
    h
}

fn holds(statement: &crate::Statement, function: &crate::Function, plan: &DirectPlan, output: Handle<crate::GlobalVariable>) -> Holds {
    use crate::Statement as S;
    let mut h = Holds::default();
    let rooted = |pointer: Handle<crate::Expression>| rooted_at(function, pointer, output);
    match *statement {
        S::Block(ref inner) => h.merge(holds_block(inner, function, plan, output)),
        S::If { ref accept, ref reject, .. } => {
            h.merge(holds_block(accept, function, plan, output));
            h.merge(holds_block(reject, function, plan, output));
        }
        S::Switch { ref cases, .. } => {
            for case in cases {
                h.merge(holds_block(&case.body, function, plan, output));
            }
        }
        S::Loop { ref body, ref continuing, .. } => {
            h.merge(holds_block(body, function, plan, output));
            h.merge(holds_block(continuing, function, plan, output));
        }
        S::Return { .. } | S::Kill => h.exits = true,
        S::Store { pointer, value } => {
            h.refused |= rooted(value);
            match place_of(function, plan, output, pointer) {
                None => {}
                Some(Some(OutputPlace::Count(_))) => h.count_stores = true,
                Some(Some(OutputPlace::Field { .. })) => h.field_stores = true,
                Some(None) => h.refused = true,
            }
        }
        S::Atomic { pointer, .. } | S::WorkGroupUniformLoad { pointer, .. } => h.refused |= rooted(pointer),
        S::Call { ref arguments, .. } => h.refused |= arguments.iter().any(|&a| rooted(a)),
        S::CooperativeStore { ref data, .. } => h.refused |= rooted(data.pointer),
        _ => {}
    }
    h
}

/// The plan by which `function`, the mesh entry point whose output variable
/// `mesh_info` names, writes its outputs directly, or `None` where it must be
/// staged (the module documentation states when).
pub fn plan(
    module: &crate::Module,
    function: &crate::Function,
    mesh_info: &crate::MeshStageInfo,
    zero_initialize_workgroup_memory: super::ZeroInitializeWorkgroupMemoryMode,
) -> Option<DirectPlan> {
    if zero_initialize_workgroup_memory != super::ZeroInitializeWorkgroupMemoryMode::None {
        return None;
    }
    let output = mesh_info.output_variable;
    // The entry point's interface marks the output variable read, for the
    // copy that follows a staged entry point; a read is a load through a
    // pointer into it.
    let reads = function.expressions.iter().any(|(_, e)| match *e {
        crate::Expression::Load { pointer } => rooted_at(function, pointer, output),
        crate::Expression::CooperativeLoad { ref data, .. } => rooted_at(function, data.pointer, output),
        _ => false,
    });
    if reads {
        return None;
    }
    let named = |f: &crate::Function| f.expressions.iter().any(|(_, e)| matches!(*e, crate::Expression::GlobalVariable(h) if h == output));
    if module.functions.iter().any(|(_, f)| named(f)) {
        return None;
    }
    let crate::TypeInner::Struct { ref members, .. } = module.types[module.global_variables[output].ty].inner else {
        return None;
    };
    let member = |builtin: crate::BuiltIn| members.iter().position(|m| m.binding == Some(crate::Binding::BuiltIn(builtin))).map(|i| i as u32);
    let mut plan = DirectPlan {
        set_counts_before: 0,
        vertices: member(crate::BuiltIn::Vertices)?,
        primitives: member(crate::BuiltIn::Primitives)?,
        vertex_count: member(crate::BuiltIn::VertexCount)?,
        primitive_count: member(crate::BuiltIn::PrimitiveCount)?,
    };
    let mut first_field_store = None;
    for (i, statement) in function.body.iter().enumerate() {
        let h = holds(statement, function, &plan, output);
        if h.refused {
            return None;
        }
        match first_field_store {
            None if h.field_stores => {
                if h.count_stores {
                    return None;
                }
                first_field_store = Some(i);
            }
            None if h.exits => return None,
            None => {}
            Some(_) if h.count_stores => return None,
            Some(_) => {}
        }
    }
    plan.set_counts_before = first_field_store?;
    Some(plan)
}
