//! The bytes a module and its validation hold: what a consumer that keeps
//! modules alive counts for them.

use alloc::{string::String, vec::Vec};
use core::mem::size_of;

use crate::{Block, Expression, Function, Module, Statement, TypeInner};

fn string_bytes(s: &Option<String>) -> usize {
    s.as_ref().map_or(0, String::capacity)
}

fn vec_bytes<T>(v: &Vec<T>) -> usize {
    v.capacity() * size_of::<T>()
}

/// A block's storage and the storage of every block and argument list nested
/// in its statements.
fn block_bytes(block: &Block) -> usize {
    block.allocated_bytes()
        + block
            .iter()
            .map(|statement| match statement {
                Statement::Block(b) => block_bytes(b),
                Statement::If { accept, reject, .. } => block_bytes(accept) + block_bytes(reject),
                Statement::Switch { cases, .. } => {
                    vec_bytes(cases) + cases.iter().map(|c| block_bytes(&c.body)).sum::<usize>()
                }
                Statement::Loop {
                    body, continuing, ..
                } => block_bytes(body) + block_bytes(continuing),
                Statement::Call { arguments, .. } => vec_bytes(arguments),
                _ => 0,
            })
            .sum::<usize>()
}

fn expressions_bytes(expressions: &crate::Arena<Expression>) -> usize {
    expressions.allocated_bytes()
        + expressions
            .iter()
            .map(|(_, e)| match e {
                Expression::Compose { components, .. } => vec_bytes(components),
                _ => 0,
            })
            .sum::<usize>()
}

fn function_bytes(f: &Function) -> usize {
    string_bytes(&f.name)
        + vec_bytes(&f.arguments)
        + f.arguments
            .iter()
            .map(|a| string_bytes(&a.name))
            .sum::<usize>()
        + f.local_variables.allocated_bytes()
        + f.local_variables
            .iter()
            .map(|(_, v)| string_bytes(&v.name))
            .sum::<usize>()
        + expressions_bytes(&f.expressions)
        + f.named_expressions.capacity()
            * (size_of::<crate::Handle<Expression>>()
                + size_of::<String>()
                + size_of::<u64>()
                + size_of::<usize>()
                + 1)
        + f.named_expressions
            .values()
            .map(String::capacity)
            .sum::<usize>()
        + block_bytes(&f.body)
}

impl Module {
    /// The bytes the module holds: every arena's storage at its capacity,
    /// each function's expressions, locals and statements, and the names and
    /// member lists they carry.
    pub fn held_bytes(&self) -> usize {
        self.types.allocated_bytes()
            + self
                .types
                .iter()
                .map(|(_, t)| {
                    string_bytes(&t.name)
                        + match &t.inner {
                            TypeInner::Struct { members, .. } => {
                                vec_bytes(members)
                                    + members.iter().map(|m| string_bytes(&m.name)).sum::<usize>()
                            }
                            _ => 0,
                        }
                })
                .sum::<usize>()
            + self.constants.allocated_bytes()
            + self
                .constants
                .iter()
                .map(|(_, c)| string_bytes(&c.name))
                .sum::<usize>()
            + self.overrides.allocated_bytes()
            + self
                .overrides
                .iter()
                .map(|(_, o)| string_bytes(&o.name))
                .sum::<usize>()
            + self.global_variables.allocated_bytes()
            + self
                .global_variables
                .iter()
                .map(|(_, g)| string_bytes(&g.name))
                .sum::<usize>()
            + expressions_bytes(&self.global_expressions)
            + self.functions.allocated_bytes()
            + self
                .functions
                .iter()
                .map(|(_, f)| function_bytes(f))
                .sum::<usize>()
            + vec_bytes(&self.entry_points)
            + self
                .entry_points
                .iter()
                .map(|e| e.name.capacity() + function_bytes(&e.function))
                .sum::<usize>()
            + self.diagnostic_filters.allocated_bytes()
    }
}
