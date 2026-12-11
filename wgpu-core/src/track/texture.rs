//! Texture Trackers
//!
//! Texture trackers are significantly more complicated than
//! the buffer trackers because textures can be in a "complex"
//! state where each individual subresource can potentially be
//! in a different state from every other subtresource. These
//! complex states are stored separately from the simple states
//! because they are signifignatly more difficult to track and
//! most resources spend the vast majority of their lives in
//! simple states.
//!
//! There are two special texture usages: `UNKNOWN` and `UNINITIALIZED`.
//! - `UNKNOWN` is only used in complex states and is used to signify
//!   that the complex state does not know anything about those subresources.
//!   It cannot leak into transitions, it is invalid to transition into UNKNOWN
//!   state.
//! - `UNINITIALIZED` is used in both simple and complex states to mean the texture
//!   is known to be in some undefined state. Any transition away from UNINITIALIZED
//!   will treat the contents as junk.

use super::{range::RangedStates, PendingTransition, PendingTransitionList};
use crate::{
    binding_model::BindGroup,
    resource::{RawResourceAccess, Texture, TextureInner, TextureView, Trackable},
    snatch::SnatchGuard,
    track::{
        skip_barrier, ResourceMetadata, ResourceMetadataProvider, ResourceUsageCompatibilityError,
        ResourceUses,
    },
};
use hal::TextureBarrier;

use arrayvec::ArrayVec;
use naga::FastHashMap;

use wgt::{strict_assert, strict_assert_eq, TextureSelector, TextureUses};

use alloc::{
    sync::{Arc, Weak},
    vec::{Drain, Vec},
};
use core::{iter, mem};

/// Returns true if the transition from `old` to `new` does not require a barrier,
/// ignoring which read-only aspect was sampled (`DEPTH_SAMPLED`/`STENCIL_SAMPLED`).
fn skip_barrier_ignore_texture_flags(
    old: TextureUses,
    ordered_uses_mask: TextureUses,
    new: TextureUses,
) -> bool {
    let aspect_sampled = TextureUses::DEPTH_SAMPLED | TextureUses::STENCIL_SAMPLED;
    skip_barrier(
        old - aspect_sampled,
        ordered_uses_mask,
        new - aspect_sampled,
    )
}

impl ResourceUses for TextureUses {
    const EXCLUSIVE: Self = Self::EXCLUSIVE;

    type Selector = TextureSelector;

    fn bits(self) -> u32 {
        Self::bits(&self)
    }

    fn any_exclusive(self) -> bool {
        self.intersects(Self::EXCLUSIVE)
    }

    fn is_invalid(self) -> bool {
        let valid_ds = [
            Self::DEPTH_WRITE | Self::STENCIL_WRITE,
            Self::DEPTH_WRITE | Self::STENCIL_READ,
            Self::STENCIL_WRITE | Self::DEPTH_READ,
            Self::DEPTH_WRITE | Self::RESOURCE | Self::STENCIL_READ,
            Self::STENCIL_WRITE | Self::RESOURCE | Self::DEPTH_READ,
            Self::DEPTH_WRITE | Self::RESOURCE | Self::STENCIL_READ | Self::STENCIL_SAMPLED,
            Self::STENCIL_WRITE | Self::RESOURCE | Self::DEPTH_READ | Self::DEPTH_SAMPLED,
        ];
        (self.any_exclusive() && self.bits().count_ones() != 1)
            || (self.intersects(Self::DEPTH_WRITE | Self::STENCIL_WRITE)
                && self.bits().count_ones() != 1
                && !valid_ds.contains(&self))
    }
}

/// Represents the complex state of textures where every subresource is potentially
/// in a different state.
#[derive(Clone, Debug, Default, PartialEq)]
struct ComplexTextureState {
    mips: ArrayVec<RangedStates<u32, TextureUses>, { hal::MAX_MIP_LEVELS as usize }>,
}

impl ComplexTextureState {
    /// Creates complex texture state for the given sizes.
    ///
    /// This state will be initialized with the UNKNOWN state, a special state
    /// which means the trakcer knows nothing about the state.
    fn new(mip_level_count: u32, array_layer_count: u32) -> Self {
        Self {
            mips: iter::repeat_with(|| {
                RangedStates::from_range(0..array_layer_count, TextureUses::UNKNOWN)
            })
            .take(mip_level_count as usize)
            .collect(),
        }
    }

    /// Initialize a complex state from a selector representing the full size of the texture
    /// and an iterator of a selector and a texture use, specifying a usage for a specific
    /// set of subresources.
    ///
    /// [`Self::to_selector_state_iter`] can be used to create such an iterator.
    ///
    /// # Safety
    ///
    /// All selectors in the iterator must be inside of the full_range selector.
    ///
    /// The full range selector must have mips and layers start at 0.
    unsafe fn from_selector_state_iter(
        full_range: TextureSelector,
        state_iter: impl Iterator<Item = (TextureSelector, TextureUses)>,
    ) -> Self {
        strict_assert_eq!(full_range.layers.start, 0);
        strict_assert_eq!(full_range.mips.start, 0);

        let mut complex =
            ComplexTextureState::new(full_range.mips.len() as u32, full_range.layers.len() as u32);
        for (selector, desired_state) in state_iter {
            strict_assert!(selector.layers.end <= full_range.layers.end);
            strict_assert!(selector.mips.end <= full_range.mips.end);

            // This should only ever happen with a wgpu bug, but let's just double
            // check that resource states don't have any conflicts.
            strict_assert_eq!(desired_state.is_invalid(), false);

            let mips = selector.mips.start as usize..selector.mips.end as usize;
            for mip in unsafe { complex.mips.get_unchecked_mut(mips) } {
                for &mut (_, ref mut state) in mip.isolate(&selector.layers, TextureUses::UNKNOWN) {
                    *state = desired_state;
                }
            }
        }
        complex
    }

    /// Convert a complex state into an iterator over all states stored.
    ///
    /// [`Self::from_selector_state_iter`] can be used to consume such an iterator.
    fn to_selector_state_iter(
        &self,
    ) -> impl Iterator<Item = (TextureSelector, TextureUses)> + Clone + '_ {
        self.mips.iter().enumerate().flat_map(|(mip, inner)| {
            let mip = mip as u32;
            {
                inner.iter().map(move |&(ref layers, inner)| {
                    (
                        TextureSelector {
                            mips: mip..mip + 1,
                            layers: layers.clone(),
                        },
                        inner,
                    )
                })
            }
        })
    }
}

/// The fewest views a bind group holds for a usage scope to keep it as one
/// entry ([`TextureUsageScope::merge_bind_group_deferred`]) rather than merge
/// each view.
const DEFERRED_GROUP_MIN_VIEWS: usize = 64;

/// Stores a bind group's texture views + their usages (within the bind group).
#[derive(Debug)]
pub(crate) struct TextureViewBindGroupState {
    views: Vec<(Arc<TextureView>, TextureUses)>,
    /// The one usage every view takes, when that usage is read-only and the
    /// group holds at least [`DEFERRED_GROUP_MIN_VIEWS`] views. Set by
    /// [`Self::optimize`].
    deferrable_use: Option<TextureUses>,
}
impl TextureViewBindGroupState {
    pub fn new() -> Self {
        Self {
            views: Vec::new(),
            deferrable_use: None,
        }
    }

    /// Optimize the texture bind group state by sorting it by ID.
    ///
    /// When this list of states is merged into a tracker, the memory
    /// accesses will be in a constant ascending order.
    pub(crate) fn optimize(&mut self) {
        self.views
            .sort_unstable_by_key(|(view, _)| view.parent.tracker_index());
        self.deferrable_use = match self.views.first() {
            Some(&(_, first))
                if self.views.len() >= DEFERRED_GROUP_MIN_VIEWS
                    && !first.any_exclusive()
                    && !first.is_invalid()
                    && self.views.iter().all(|&(_, usage)| usage == first) =>
            {
                Some(first)
            }
            _ => None,
        };
    }

    /// The usage every view of the group takes, if a usage scope may keep
    /// the group as one entry.
    pub(crate) fn deferrable_use(&self) -> Option<TextureUses> {
        self.deferrable_use
    }

    /// The views of the texture whose tracker index is `index`. The views
    /// must be sorted ([`Self::optimize`]).
    fn views_of(&self, index: usize) -> &[(Arc<TextureView>, TextureUses)] {
        let start = self
            .views
            .partition_point(|(view, _)| view.parent.tracker_index().as_usize() < index);
        let len = self.views[start..]
            .iter()
            .take_while(|(view, _)| view.parent.tracker_index().as_usize() == index)
            .count();
        &self.views[start..start + len]
    }

    /// Whether the group holds a view of the texture whose tracker index is
    /// `index`. The views must be sorted ([`Self::optimize`]).
    fn holds(&self, index: usize) -> bool {
        !self.views_of(index).is_empty()
    }

    /// Adds the given resource with the given state.
    pub fn insert_single(&mut self, view: Arc<TextureView>, usage: TextureUses) {
        self.views.push((view, usage));
    }

    /// Returns an iterator over the parent textures of the tracked views. May contain
    /// duplicates.
    pub fn used_textures(&self) -> impl Iterator<Item = &Arc<Texture>> {
        self.views.iter().map(|(v, _)| &v.parent)
    }
}

/// Container for corresponding simple and complex texture states.
#[derive(Debug)]
pub(crate) struct TextureStateSet {
    simple: Vec<TextureUses>,
    complex: FastHashMap<usize, ComplexTextureState>,
}

impl TextureStateSet {
    fn new() -> Self {
        Self {
            simple: Vec::new(),
            complex: FastHashMap::default(),
        }
    }

    fn set_size(&mut self, size: usize) {
        self.simple.resize(size, TextureUses::UNINITIALIZED);
    }

    fn size(&self) -> usize {
        self.simple.len()
    }

    /// SAFETY: `index` must be in bounds.
    unsafe fn get_unchecked(
        &self,
        index: usize,
    ) -> SingleOrManyStates<TextureUses, &ComplexTextureState> {
        let simple = unsafe { *self.simple.get_unchecked(index) };
        if simple == TextureUses::COMPLEX {
            SingleOrManyStates::Many(unsafe { self.complex.get(&index).unwrap_unchecked() })
        } else {
            SingleOrManyStates::Single(simple)
        }
    }

    /// # Safety
    ///
    /// The `index` must be in bounds.
    unsafe fn get_mut_unchecked(
        &mut self,
        index: usize,
    ) -> SingleOrManyStates<&mut TextureUses, &mut ComplexTextureState> {
        let simple = unsafe { self.simple.get_unchecked_mut(index) };
        if *simple == TextureUses::COMPLEX {
            SingleOrManyStates::Many(unsafe { self.complex.get_mut(&index).unwrap_unchecked() })
        } else {
            SingleOrManyStates::Single(simple)
        }
    }

    /// # Safety
    ///
    /// The `index` must be in bounds.
    unsafe fn insert_simple_unchecked(&mut self, index: usize, simple: TextureUses) {
        unsafe { *self.simple.get_unchecked_mut(index) = simple };
    }

    /// # Safety
    ///
    /// The `index` must be in bounds.
    unsafe fn insert_complex_unchecked(&mut self, index: usize, complex: ComplexTextureState) {
        unsafe { *self.simple.get_unchecked_mut(index) = TextureUses::COMPLEX };
        self.complex.insert(index, complex);
    }

    /// # Safety
    ///
    /// The `index` must be in bounds.
    unsafe fn make_simple_unchecked(&mut self, index: usize, simple: TextureUses) {
        unsafe { *self.simple.get_unchecked_mut(index) = simple };
        unsafe { self.complex.remove(&index).unwrap_unchecked() };
    }

    /// # Safety
    ///
    /// The `index` must be in bounds.
    unsafe fn make_complex_unchecked(&mut self, index: usize, complex: ComplexTextureState) {
        unsafe { *self.simple.get_unchecked_mut(index) = TextureUses::COMPLEX };
        self.complex.insert(index, complex);
    }

    fn tracker_assert_in_bounds(&self, index: usize) {
        strict_assert!(index < self.size());
    }
}

/// Stores all texture state within a single usage scope.
#[derive(Debug)]
pub(crate) struct TextureUsageScope {
    set: TextureStateSet,
    metadata: ResourceMetadata<Arc<Texture>>,
    ordered_uses_mask: TextureUses,
    /// Bind groups the scope keeps as one entry each instead of holding
    /// their views in `set`. Every view of such a group takes the group's
    /// one read-only usage, and they all take the same usage. A texture of
    /// one of them that the scope also holds in `set` holds there the
    /// group's views of it as well, so `set` states every usage the scope
    /// has of the textures it holds.
    deferred: Vec<Arc<BindGroup>>,
}

impl Default for TextureUsageScope {
    fn default() -> Self {
        Self {
            set: TextureStateSet::new(),
            metadata: ResourceMetadata::new(),
            ordered_uses_mask: TextureUses::empty(),
            deferred: Vec::new(),
        }
    }
}

impl TextureUsageScope {
    fn tracker_assert_in_bounds(&self, index: usize) {
        self.metadata.tracker_assert_in_bounds(index);
        self.set.tracker_assert_in_bounds(index);
    }

    /// Removes every texture from the scope, keeping its tables at their
    /// size, so a pooled scope taken again for a device with as many
    /// textures is already sized. The states of the textures it held go back
    /// to uninitialized.
    pub fn clear(&mut self) {
        for index in self.metadata.owned_indices() {
            // SAFETY: an owned index is in bounds for the state set.
            unsafe { *self.set.simple.get_unchecked_mut(index) = TextureUses::UNINITIALIZED };
        }
        self.set.complex.clear();
        self.metadata.clear_owned();
        self.deferred.clear();
    }

    /// Lets go of the bind groups the scope keeps as one entry each, once
    /// a tracker has taken their views ([`TextureTracker::set_deferred_from_usage_scope`]).
    pub fn clear_deferred(&mut self) {
        self.deferred.clear();
    }

    /// Sets the size of all the vectors inside the tracker.
    ///
    /// Must be called with the highest possible Texture ID before
    /// all unsafe functions are called.
    pub fn set_size(&mut self, size: usize) {
        self.set.set_size(size);
        self.metadata.set_size(size);
    }

    pub fn set_ordered_uses_mask(&mut self, ordered_uses_mask: TextureUses) {
        self.ordered_uses_mask = ordered_uses_mask;
    }

    /// Returns true if the tracker owns no resources.
    ///
    /// This is a O(n) operation.
    pub(crate) fn is_empty(&self) -> bool {
        self.metadata.is_empty() && self.deferred.is_empty()
    }

    /// Before the scope first holds the texture at `index` in `set`, adds
    /// the views of it held by the groups it keeps as one entry, so the
    /// usage about to be merged is merged with theirs.
    ///
    /// # Safety
    ///
    /// `index` must be in bounds.
    unsafe fn expand_deferred(
        &mut self,
        index: usize,
    ) -> Result<(), ResourceUsageCompatibilityError> {
        if self.deferred.is_empty() || unsafe { self.metadata.contains_unchecked(index) } {
            return Ok(());
        }
        for group in self.deferred.iter() {
            for (view, usage) in group.used.views.views_of(index) {
                unsafe {
                    insert_or_merge(
                        &view.parent.full_range,
                        &mut self.set,
                        &mut self.metadata,
                        index,
                        TextureStateProvider::Selector {
                            selector: view.selector.clone(),
                            state: *usage,
                        },
                        ResourceMetadataProvider::Direct {
                            resource: &view.parent,
                        },
                    )?
                };
            }
        }
        Ok(())
    }

    /// Merges a bind group's views into the scope, keeping the group as one
    /// entry when its views allow it ([`TextureViewBindGroupState::deferrable_use`])
    /// and every group the scope keeps so takes the same usage. Returns
    /// whether the group was kept as one entry.
    ///
    /// A group kept so costs the scope nothing per view: a texture of it
    /// that the scope comes to hold otherwise, before or after, is merged
    /// with the group's views of it, so usage conflicts are found as they
    /// are when every view is merged.
    ///
    /// # Safety
    ///
    /// [`Self::set_size`] must be called with the maximum possible Texture ID
    /// before this method is called.
    pub unsafe fn merge_bind_group_deferred(
        &mut self,
        bind_group: &Arc<BindGroup>,
    ) -> Result<bool, ResourceUsageCompatibilityError> {
        let views = &bind_group.used.views;
        let usage = views.deferrable_use();
        let keepable = usage.is_some()
            && self
                .deferred
                .iter()
                .all(|group| group.used.views.deferrable_use() == usage);
        if !keepable {
            unsafe { self.merge_bind_group(views)? };
            return Ok(false);
        }
        if self
            .deferred
            .iter()
            .any(|group| Arc::ptr_eq(group, bind_group))
        {
            return Ok(true);
        }

        let held = self
            .metadata
            .owned_indices()
            .filter(|&index| views.holds(index))
            .collect::<Vec<_>>();
        for index in held {
            for (view, usage) in views.views_of(index) {
                unsafe {
                    self.merge_single_in_set(&view.parent, Some(view.selector.clone()), *usage)?
                };
            }
        }
        self.deferred.push(bind_group.clone());
        Ok(true)
    }

    /// Merge the list of texture states in the given usage scope into this UsageScope.
    ///
    /// If any of the resulting states is invalid, stops the merge and returns a usage
    /// conflict with the details of the invalid state.
    ///
    /// If the given tracker uses IDs higher than the length of internal vectors,
    /// the vectors will be extended. A call to set_size is not needed.
    pub fn merge_usage_scope(
        &mut self,
        scope: &Self,
    ) -> Result<(), ResourceUsageCompatibilityError> {
        let incoming_size = scope.set.size();
        if incoming_size > self.set.size() {
            self.set_size(incoming_size);
        }

        for index in scope.metadata.owned_indices() {
            self.tracker_assert_in_bounds(index);
            scope.tracker_assert_in_bounds(index);

            unsafe { self.expand_deferred(index)? };

            let texture_selector =
                unsafe { &scope.metadata.get_resource_unchecked(index).full_range };
            unsafe {
                insert_or_merge(
                    texture_selector,
                    &mut self.set,
                    &mut self.metadata,
                    index,
                    TextureStateProvider::TextureSet { set: &scope.set },
                    ResourceMetadataProvider::Indirect {
                        metadata: &scope.metadata,
                    },
                )?
            };
        }

        Ok(())
    }

    /// Merge the list of texture states in the given bind group into this usage scope.
    ///
    /// If any of the resulting states is invalid, stops the merge and returns a usage
    /// conflict with the details of the invalid state.
    ///
    /// Because bind groups do not check if the union of all their states is valid,
    /// this method is allowed to return Err on the first bind group bound.
    ///
    /// # Safety
    ///
    /// [`Self::set_size`] must be called with the maximum possible Buffer ID before this
    /// method is called.
    pub unsafe fn merge_bind_group(
        &mut self,
        bind_group: &TextureViewBindGroupState,
    ) -> Result<(), ResourceUsageCompatibilityError> {
        for (view, usage) in bind_group.views.iter() {
            unsafe { self.merge_single(&view.parent, Some(view.selector.clone()), *usage)? };
        }

        Ok(())
    }

    /// Merge a single state into the UsageScope.
    ///
    /// If the resulting state is invalid, returns a usage
    /// conflict with the details of the invalid state.
    ///
    /// # Safety
    ///
    /// Unlike other trackers whose merge_single is safe, this method is only
    /// called where there is already other unsafe tracking functions active,
    /// so we can prove this unsafe "for free".
    ///
    /// [`Self::set_size`] must be called with the maximum possible Buffer ID before this
    /// method is called.
    pub unsafe fn merge_single(
        &mut self,
        texture: &Arc<Texture>,
        selector: Option<TextureSelector>,
        new_state: TextureUses,
    ) -> Result<(), ResourceUsageCompatibilityError> {
        let index = texture.tracker_index().as_usize();

        self.tracker_assert_in_bounds(index);

        unsafe { self.expand_deferred(index)? };
        unsafe { self.merge_single_in_set(texture, selector, new_state) }
    }

    /// [`Self::merge_single`], leaving the groups the scope keeps as one
    /// entry aside.
    ///
    /// # Safety
    ///
    /// As [`Self::merge_single`].
    unsafe fn merge_single_in_set(
        &mut self,
        texture: &Arc<Texture>,
        selector: Option<TextureSelector>,
        new_state: TextureUses,
    ) -> Result<(), ResourceUsageCompatibilityError> {
        let index = texture.tracker_index().as_usize();

        self.tracker_assert_in_bounds(index);

        let texture_selector = &texture.full_range;
        unsafe {
            insert_or_merge(
                texture_selector,
                &mut self.set,
                &mut self.metadata,
                index,
                TextureStateProvider::from_option(selector, new_state),
                ResourceMetadataProvider::Direct { resource: texture },
            )?
        };

        Ok(())
    }
}

pub(crate) trait TextureTrackerSetSingle {
    fn set_single(
        &mut self,
        texture: &Arc<Texture>,
        selector: TextureSelector,
        new_state: TextureUses,
    ) -> Drain<'_, PendingTransition<TextureUses>>;
}

/// Whether a command buffer takes a group kept as one entry without setting
/// the state of each texture it holds: the textures stand at the group's usage
/// for the whole command buffer, set only once something else sets their
/// state, and the device's tracker settles them once per group rather than
/// at every submission ([`DeviceTextureTracker`]). On by default; off, every
/// command buffer sets every texture of each group it takes, and every
/// submission walks them.
pub static LAZY_GROUP_TAKES: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(true);

/// How many times a device's tracker has set a texture's state from a
/// submitted command buffer: each texture with an entry in it, and each
/// texture of a group it took that the tracker set to the group's usage.
pub static SUBMITTED_TEXTURE_SETS: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(0);

fn count_submitted_sets(n: usize) {
    SUBMITTED_TEXTURE_SETS.fetch_add(n as u64, core::sync::atomic::Ordering::Relaxed);
}

/// A bind group a usage scope kept as one entry, whose views a
/// [`TextureTracker`] has taken: every view's subresources are in the group's
/// usage, except on the textures listed in `changed`.
struct TakenGroup {
    group: Arc<BindGroup>,
    usage: TextureUses,
    /// Tracker indices of the group's textures whose state the tracker has
    /// set since it took the group's views. May repeat an index.
    changed: Vec<usize>,
}

/// Stores all texture state within a command buffer.
pub(crate) struct TextureTracker {
    start_set: TextureStateSet,
    end_set: TextureStateSet,

    metadata: ResourceMetadata<Arc<Texture>>,

    temp: Vec<PendingTransition<TextureUses>>,

    ordered_uses_mask: TextureUses,

    /// The groups kept as one entry whose views this tracker has taken, so
    /// taking a group again sets only the textures changed since. A texture
    /// a taken group holds and the tracker has no entry for stands at that
    /// group's usage for the whole command buffer, from its start: the
    /// tracker sets it only once something else sets its state
    /// ([`Self::materialize`]), and the device's tracker settles it at submit
    /// ([`DeviceTextureTracker::set_from_tracker_and_drain_transitions`]).
    taken: Vec<TakenGroup>,
    /// How many groups the tracker had taken before the latest
    /// [`Self::set_deferred_from_usage_scope`]: the textures that call left to
    /// its caller stand at none of the groups it took, so they take their
    /// state from the groups taken before it.
    fresh_from: usize,
    /// How many times the tracker set the state of a texture (all of it, or
    /// the subresources one view or copy names), with the sets of the
    /// trackers it took states from ([`Self::set_from_tracker`]).
    states_set: u64,
}

impl TextureTracker {
    pub fn new(ordered_uses_mask: TextureUses) -> Self {
        Self {
            start_set: TextureStateSet::new(),
            end_set: TextureStateSet::new(),

            metadata: ResourceMetadata::new(),

            temp: Vec::new(),

            ordered_uses_mask,

            taken: Vec::new(),
            fresh_from: 0,

            states_set: 0,
        }
    }

    /// How many times the tracker set the state of a texture since this was
    /// last asked ([`Self::states_set`]).
    pub fn take_states_set(&mut self) -> u64 {
        mem::take(&mut self.states_set)
    }

    fn tracker_assert_in_bounds(&self, index: usize) {
        self.metadata.tracker_assert_in_bounds(index);
        self.start_set.tracker_assert_in_bounds(index);
        self.end_set.tracker_assert_in_bounds(index);
    }

    /// Notes that the state of the texture at `index` was set, for each
    /// taken group holding it that the texture may no longer satisfy, except
    /// the group at `except` in `taken`.
    fn note_set(&mut self, index: usize, except: Option<usize>) {
        self.states_set += 1;
        if self.taken.is_empty() {
            return;
        }
        // SAFETY: the tracker holds the texture whose state was just set, so
        // `index` is in bounds.
        let state = unsafe { *self.end_set.simple.get_unchecked(index) };
        for (position, taken) in self.taken.iter_mut().enumerate() {
            if Some(position) == except || state == taken.usage {
                continue;
            }
            if taken.group.used.views.holds(index) {
                taken.changed.push(index);
            }
        }
    }

    /// Sets each of `views` to `usage`, the views of the taken group at
    /// `group` in `taken`. A view naming the subresources of the texture the
    /// view before it named is set already.
    fn set_views(
        &mut self,
        views: &[(Arc<TextureView>, TextureUses)],
        usage: TextureUses,
        group: usize,
    ) {
        let mut previous: Option<&TextureView> = None;
        for (view, _) in views {
            if previous.is_some_and(|p| {
                Arc::ptr_eq(&p.parent, &view.parent) && p.selector == view.selector
            }) {
                continue;
            }
            previous = Some(view);
            let index = view.parent.tracker_index().as_usize();
            self.allow_index(index);
            self.tracker_assert_in_bounds(index);
            // SAFETY: `allow_index` made `index` valid for every set.
            unsafe {
                insert_or_barrier_update(
                    &view.parent.full_range,
                    Some(&mut self.start_set),
                    &mut self.end_set,
                    &mut self.metadata,
                    index,
                    TextureStateProvider::Selector {
                        selector: view.selector.clone(),
                        state: usage,
                    },
                    None,
                    ResourceMetadataProvider::Direct {
                        resource: &view.parent,
                    },
                    &mut self.temp,
                    self.ordered_uses_mask,
                )
            };
            self.note_set(index, Some(group));
        }
    }

    /// Sets the textures of the bind groups `scope` keeps as one entry to
    /// the groups' usage, leaving out the textures `scope` holds in its own
    /// set, which [`Self::set_from_usage_scope`] or
    /// [`Self::set_and_remove_from_usage_scope_sparse`] set afterwards.
    ///
    /// The first time the tracker takes a group it sets every view of it;
    /// after that only the textures whose state it set since, so a group
    /// taken again costs the textures that changed, not the group's size.
    ///
    /// If a transition is needed to get the textures into the needed state,
    /// those transitions are stored within the tracker. A subsequent
    /// call to [`Self::drain_transitions`] is needed to get those transitions.
    pub fn set_deferred_from_usage_scope(&mut self, scope: &TextureUsageScope) {
        self.fresh_from = self.taken.len();
        for group in scope.deferred.iter() {
            let usage = group
                .used
                .views
                .deferrable_use()
                .expect("a group kept as one entry has one usage");
            self.take_group(group, usage, |index| scope.metadata.contains(index));
        }
    }

    /// Takes the views of `group`, kept as one entry at `usage`, leaving out
    /// the textures `held` names, which the caller sets afterwards.
    ///
    /// Taken again, the group sets the textures whose state the tracker set
    /// since. Taken the first time, it sets the textures the tracker already
    /// has an entry for; the others stand at its usage with no entry of
    /// their own ([`LAZY_GROUP_TAKES`]), unless an earlier group holds them
    /// at another usage, when they are set.
    fn take_group(
        &mut self,
        group: &Arc<BindGroup>,
        usage: TextureUses,
        held: impl Fn(usize) -> bool,
    ) {
        let views = &group.used.views;
        if let Some(position) = self
            .taken
            .iter()
            .position(|taken| Arc::ptr_eq(&taken.group, group))
        {
            let mut changed = mem::take(&mut self.taken[position].changed);
            changed.sort_unstable();
            changed.dedup();
            for &index in changed.iter() {
                if !held(index) {
                    self.set_views(views.views_of(index), usage, position);
                }
            }
            changed.clear();
            self.taken[position].changed = changed;
            return;
        }

        let position = self.taken.len();
        let lazy = LAZY_GROUP_TAKES.load(core::sync::atomic::Ordering::Relaxed);
        if lazy {
            // The textures with an entry of their own that the group holds.
            let entered: Vec<usize> = self
                .metadata
                .owned_indices()
                .filter(|&index| !held(index) && views.holds(index))
                .collect();
            // The textures an earlier group holds at another usage.
            let mut crossed = Vec::new();
            if self.taken.iter().any(|t| t.usage != usage) {
                let mut rest = views.views.as_slice();
                while let Some((first, _)) = rest.first() {
                    let index = first.parent.tracker_index().as_usize();
                    let len = rest
                        .iter()
                        .take_while(|(view, _)| view.parent.tracker_index().as_usize() == index)
                        .count();
                    rest = &rest[len..];
                    if !held(index)
                        && !self.metadata.contains(index)
                        && self
                            .taken_holding(index, position)
                            .is_some_and(|p| self.taken[p].usage != usage)
                    {
                        crossed.push(index);
                    }
                }
            }
            for &index in &crossed {
                self.materialize(index, position);
            }
            self.taken.push(TakenGroup {
                group: group.clone(),
                usage,
                changed: Vec::new(),
            });
            for index in entered.into_iter().chain(crossed) {
                self.set_views(views.views_of(index), usage, position);
            }
            return;
        }

        self.taken.push(TakenGroup {
            group: group.clone(),
            usage,
            changed: Vec::new(),
        });
        let mut rest = views.views.as_slice();
        while let Some((first, _)) = rest.first() {
            let index = first.parent.tracker_index().as_usize();
            let len = rest
                .iter()
                .take_while(|(view, _)| view.parent.tracker_index().as_usize() == index)
                .count();
            let (texture_views, tail) = rest.split_at(len);
            if !held(index) {
                self.materialize(index, position);
                self.set_views(texture_views, usage, position);
            }
            rest = tail;
        }
    }

    /// The position in `taken`, among its first `before` groups, of the
    /// first group holding a view of the texture at `index`.
    fn taken_holding(&self, index: usize, before: usize) -> Option<usize> {
        self.taken[..before.min(self.taken.len())]
            .iter()
            .position(|taken| taken.group.used.views.holds(index))
    }

    /// Gives the texture at `index`, which a taken group among the first
    /// `before` holds and the tracker has no entry for, an entry at that
    /// group's usage: the state it has stood at since the group was taken.
    /// The tracker then sets its state as it sets any other's.
    fn materialize(&mut self, index: usize, before: usize) {
        if self.metadata.contains(index) {
            return;
        }
        if let Some(position) = self.taken_holding(index, before) {
            let group = self.taken[position].group.clone();
            let usage = self.taken[position].usage;
            self.set_views(group.used.views.views_of(index), usage, position);
        }
    }

    /// Whether the texture at `index` stands at a taken group's usage with no
    /// entry of its own.
    fn implicit(&self, index: usize) -> bool {
        !self.metadata.contains(index) && self.taken_holding(index, self.taken.len()).is_some()
    }

    /// The groups this tracker took, each with its usage: the textures they
    /// hold that [`Self::used_resources`] leaves out stand at that usage for
    /// the whole command buffer.
    pub(crate) fn taken_groups(&self) -> impl Iterator<Item = (&Arc<BindGroup>, TextureUses)> + '_ {
        self.taken.iter().map(|t| (&t.group, t.usage))
    }

    /// Sets the size of all the vectors inside the tracker.
    ///
    /// Must be called with the highest possible Texture ID before
    /// all unsafe functions are called.
    pub fn set_size(&mut self, size: usize) {
        self.start_set.set_size(size);
        self.end_set.set_size(size);

        self.metadata.set_size(size);
    }

    /// Removes every texture from the tracker, keeping its tables at their
    /// size. The states of the textures it held go back to uninitialized.
    pub fn clear(&mut self) {
        for index in self.metadata.owned_indices() {
            // SAFETY: an owned index is in bounds for both state sets.
            unsafe {
                *self.start_set.simple.get_unchecked_mut(index) = TextureUses::UNINITIALIZED;
                *self.end_set.simple.get_unchecked_mut(index) = TextureUses::UNINITIALIZED;
            }
        }
        self.start_set.complex.clear();
        self.end_set.complex.clear();
        self.metadata.clear_owned();
        self.temp.clear();
        self.taken.clear();
        self.fresh_from = 0;
        self.states_set = 0;
    }

    /// Extend the vectors to let the given index be valid.
    fn allow_index(&mut self, index: usize) {
        if index >= self.start_set.size() {
            self.set_size(index + 1);
        }
    }

    /// Returns true if the tracker owns the given texture.
    pub fn contains(&self, texture: &Texture) -> bool {
        let index = texture.tracker_index().as_usize();
        self.metadata.contains(index) || self.implicit(index)
    }

    /// Returns a list of all textures tracked.
    pub fn used_resources(&self) -> impl Iterator<Item = &Arc<Texture>> + '_ {
        self.metadata.owned_resources()
    }
    /// Drain all currently pending transitions.
    pub fn drain_transitions<'a>(
        &'a mut self,
        snatch_guard: &'a SnatchGuard<'a>,
    ) -> (PendingTransitionList, Vec<Option<&'a TextureInner>>) {
        let mut textures = Vec::new();
        let transitions = self
            .temp
            .drain(..)
            .inspect(|pending| {
                let tex = unsafe { self.metadata.get_resource_unchecked(pending.id as _) };
                textures.push(tex.try_inner(snatch_guard).ok());
            })
            .collect();
        (transitions, textures)
    }

    /// Sets the state of a single texture.
    ///
    /// If a transition is needed to get the texture into the given state, that transition
    /// is returned.
    ///
    /// If the ID is higher than the length of internal vectors,
    /// the vectors will be extended. A call to set_size is not needed.
    pub fn set_single(
        &mut self,
        texture: &Arc<Texture>,
        selector: TextureSelector,
        new_state: TextureUses,
    ) -> Drain<'_, PendingTransition<TextureUses>> {
        let index = texture.tracker_index().as_usize();

        self.allow_index(index);

        self.tracker_assert_in_bounds(index);

        self.materialize(index, self.taken.len());
        unsafe {
            insert_or_barrier_update(
                &texture.full_range,
                Some(&mut self.start_set),
                &mut self.end_set,
                &mut self.metadata,
                index,
                TextureStateProvider::Selector {
                    selector,
                    state: new_state,
                },
                None,
                ResourceMetadataProvider::Direct { resource: texture },
                &mut self.temp,
                self.ordered_uses_mask,
            )
        }
        self.note_set(index, None);

        self.temp.drain(..)
    }

    /// Sets the given state for all texture in the given tracker.
    ///
    /// If a transition is needed to get the texture into the needed state,
    /// those transitions are stored within the tracker. A subsequent
    /// call to [`Self::drain_transitions`] is needed to get those transitions.
    ///
    /// If the ID is higher than the length of internal vectors,
    /// the vectors will be extended. A call to set_size is not needed.
    pub fn set_from_tracker(&mut self, tracker: &Self) {
        let incoming_size = tracker.start_set.size();
        if incoming_size > self.start_set.size() {
            self.set_size(incoming_size);
        }
        self.states_set += tracker.states_set;

        // The groups `tracker` took stand at their usage throughout it, as
        // they would had this tracker taken them; the textures it has entries
        // for are set after them, from the groups taken before.
        let before = self.taken.len();
        for taken in tracker.taken.iter() {
            self.take_group(&taken.group, taken.usage, |index| {
                tracker.metadata.contains(index)
            });
        }

        for index in tracker.metadata.owned_indices() {
            self.tracker_assert_in_bounds(index);
            tracker.tracker_assert_in_bounds(index);
            self.materialize(index, before);
            unsafe {
                let texture_selector = &tracker.metadata.get_resource_unchecked(index).full_range;
                insert_or_barrier_update(
                    texture_selector,
                    Some(&mut self.start_set),
                    &mut self.end_set,
                    &mut self.metadata,
                    index,
                    TextureStateProvider::TextureSet {
                        set: &tracker.start_set,
                    },
                    Some(TextureStateProvider::TextureSet {
                        set: &tracker.end_set,
                    }),
                    ResourceMetadataProvider::Indirect {
                        metadata: &tracker.metadata,
                    },
                    &mut self.temp,
                    self.ordered_uses_mask,
                );
            }
            self.note_set(index, None);
        }
    }

    /// Sets the given state for all textures in the given UsageScope.
    ///
    /// If a transition is needed to get the textures into the needed state,
    /// those transitions are stored within the tracker. A subsequent
    /// call to [`Self::drain_transitions`] is needed to get those transitions.
    ///
    /// If the ID is higher than the length of internal vectors,
    /// the vectors will be extended. A call to set_size is not needed.
    pub fn set_from_usage_scope(&mut self, scope: &TextureUsageScope) {
        let incoming_size = scope.set.size();
        if incoming_size > self.start_set.size() {
            self.set_size(incoming_size);
        }

        self.set_deferred_from_usage_scope(scope);
        let before = self.fresh_from;

        for index in scope.metadata.owned_indices() {
            self.tracker_assert_in_bounds(index);
            scope.tracker_assert_in_bounds(index);
            self.materialize(index, before);
            unsafe {
                let texture_selector = &scope.metadata.get_resource_unchecked(index).full_range;
                insert_or_barrier_update(
                    texture_selector,
                    Some(&mut self.start_set),
                    &mut self.end_set,
                    &mut self.metadata,
                    index,
                    TextureStateProvider::TextureSet { set: &scope.set },
                    None,
                    ResourceMetadataProvider::Indirect {
                        metadata: &scope.metadata,
                    },
                    &mut self.temp,
                    self.ordered_uses_mask,
                );
            }
            self.note_set(index, None);
        }
    }

    /// Iterates through all textures in the given bind group and adopts
    /// the state given for those textures in the UsageScope. It also
    /// removes all touched textures from the usage scope.
    ///
    /// If a transition is needed to get the textures into the needed state,
    /// those transitions are stored within the tracker. A subsequent
    /// call to [`Self::drain_transitions`] is needed to get those transitions.
    ///
    /// This is a really funky method used by Compute Passes to generate
    /// barriers after a call to dispatch without needing to iterate
    /// over all elements in the usage scope. We use each the
    /// bind group as a source of which IDs to look at. The bind groups
    /// must have first been added to the usage scope.
    ///
    /// # Panics
    ///
    /// If a resource in `bind_group_state` is not found in the usage scope.
    pub fn set_and_remove_from_usage_scope_sparse(
        &mut self,
        scope: &mut TextureUsageScope,
        bind_group_state: &TextureViewBindGroupState,
    ) {
        let incoming_size = scope.set.size();
        if incoming_size > self.start_set.size() {
            self.set_size(incoming_size);
        }

        for (view, _) in bind_group_state.views.iter() {
            let index = view.parent.tracker_index().as_usize();
            scope.tracker_assert_in_bounds(index);

            if unsafe { !scope.metadata.contains_unchecked(index) } {
                continue;
            }
            self.materialize(index, self.fresh_from);
            let texture_selector = &view.parent.full_range;
            // SAFETY: we checked that the index is in bounds for the scope, and
            // called `set_size` to ensure it is valid for `self`.
            unsafe {
                insert_or_barrier_update(
                    texture_selector,
                    Some(&mut self.start_set),
                    &mut self.end_set,
                    &mut self.metadata,
                    index,
                    TextureStateProvider::TextureSet { set: &scope.set },
                    None,
                    ResourceMetadataProvider::Indirect {
                        metadata: &scope.metadata,
                    },
                    &mut self.temp,
                    self.ordered_uses_mask,
                )
            };
            self.note_set(index, None);

            unsafe { scope.metadata.remove(index) };
        }
    }
}

impl TextureTrackerSetSingle for TextureTracker {
    fn set_single(
        &mut self,
        texture: &Arc<Texture>,
        selector: TextureSelector,
        new_state: TextureUses,
    ) -> Drain<'_, PendingTransition<TextureUses>> {
        self.set_single(texture, selector, new_state)
    }
}

/// A group a submitted command buffer took without entries for its textures
/// ([`LAZY_GROUP_TAKES`]), whose textures the device's tracker has set to its
/// usage: they stand there except the ones listed in `changed`.
struct SettledGroup {
    group: Weak<BindGroup>,
    usage: TextureUses,
    /// Tracker indices of the group's textures whose state the device's
    /// tracker set since, to something other than `usage`. May repeat an
    /// index.
    changed: Vec<usize>,
}

/// Stores all texture state within a device.
pub(crate) struct DeviceTextureTracker {
    current_state_set: TextureStateSet,
    metadata: ResourceMetadata<Weak<Texture>>,
    temp: Vec<PendingTransition<TextureUses>>,
    ordered_uses_mask: TextureUses,
    /// The groups whose textures the tracker has set to their usage, so a
    /// submission taking one again sets only the textures changed since.
    settled: Vec<SettledGroup>,
}

impl DeviceTextureTracker {
    pub fn new(ordered_uses_mask: TextureUses) -> Self {
        Self {
            current_state_set: TextureStateSet::new(),
            metadata: ResourceMetadata::new(),
            temp: Vec::new(),
            ordered_uses_mask,
            settled: Vec::new(),
        }
    }

    fn tracker_assert_in_bounds(&self, index: usize) {
        self.metadata.tracker_assert_in_bounds(index);
        self.current_state_set.tracker_assert_in_bounds(index);
    }

    /// Notes that the tracker set the state of the texture at `index`, for
    /// each settled group holding it that it no longer stands at.
    fn note_set(&mut self, index: usize) {
        if self.settled.is_empty() {
            return;
        }
        // SAFETY: the tracker just set the state at `index`, so it is in bounds.
        let state = unsafe { *self.current_state_set.simple.get_unchecked(index) };
        for settled in self.settled.iter_mut() {
            if state == settled.usage {
                continue;
            }
            if settled
                .group
                .upgrade()
                .is_some_and(|group| group.used.views.holds(index))
            {
                settled.changed.push(index);
            }
        }
    }

    /// Sets the textures `group` holds, which a command buffer took at
    /// `usage` without entries for them, to that usage, leaving out the ones
    /// `entered` names (the command buffer has entries for those, which the
    /// caller sets). The first time a group is settled every texture it holds
    /// is set; after that only the ones the tracker set since.
    fn settle_group(
        &mut self,
        group: &Arc<BindGroup>,
        usage: TextureUses,
        entered: impl Fn(usize) -> bool,
    ) {
        let views = &group.used.views;
        let position = self
            .settled
            .iter()
            .position(|s| s.usage == usage && core::ptr::eq(s.group.as_ptr(), Arc::as_ptr(group)));
        let indices: Vec<usize> = match position {
            Some(position) => {
                let mut changed = mem::take(&mut self.settled[position].changed);
                changed.sort_unstable();
                changed.dedup();
                changed
            }
            None => {
                let mut indices: Vec<usize> = views
                    .views
                    .iter()
                    .map(|(view, _)| view.parent.tracker_index().as_usize())
                    .collect();
                indices.dedup();
                indices
            }
        };
        let mut kept = Vec::new();
        let mut set = 0;
        for index in indices {
            if entered(index) {
                // The command buffer leaves it where its own entry ends: it
                // stays changed for the next submission taking the group.
                kept.push(index);
                continue;
            }
            for (view, _) in views.views_of(index) {
                self.allow_index(index);
                self.tracker_assert_in_bounds(index);
                let provider = TextureStateProvider::Selector {
                    selector: view.selector.clone(),
                    state: usage,
                };
                unsafe {
                    barrier(
                        &view.parent.full_range,
                        &self.current_state_set,
                        index,
                        provider.clone(),
                        &mut self.temp,
                        self.ordered_uses_mask,
                    );
                    update(
                        &view.parent.full_range,
                        &mut self.current_state_set,
                        index,
                        provider,
                    );
                }
            }
            self.note_set(index);
            set += 1;
        }
        count_submitted_sets(set);
        let position = match position {
            Some(position) => position,
            None => {
                self.settled.push(SettledGroup {
                    group: Arc::downgrade(group),
                    usage,
                    changed: Vec::new(),
                });
                self.settled.len() - 1
            }
        };
        // Setting the group's own textures noted none of them for it.
        self.settled[position].changed = kept;
    }

    /// Extend the vectors to let the given index be valid.
    fn allow_index(&mut self, index: usize) {
        if index >= self.current_state_set.size() {
            self.current_state_set.set_size(index + 1);
            self.metadata.set_size(index + 1);
        }
    }

    /// Returns a list of all textures tracked.
    pub fn used_resources(&self) -> impl Iterator<Item = &Weak<Texture>> + '_ {
        self.metadata.owned_resources()
    }

    /// Inserts a single texture and a state into the resource tracker.
    ///
    /// If the resource already exists in the tracker, it will be overwritten.
    pub fn insert_single(&mut self, texture: &Arc<Texture>, state: TextureUses) {
        let index = texture.tracker_index().as_usize();

        self.allow_index(index);

        self.tracker_assert_in_bounds(index);

        unsafe {
            insert(
                None,
                None,
                &mut self.current_state_set,
                &mut self.metadata,
                index,
                TextureStateProvider::KnownSingle { state },
                None,
                ResourceMetadataProvider::Direct {
                    resource: &Arc::downgrade(texture),
                },
            )
        };
    }

    /// Sets the state of a single texture.
    ///
    /// If a transition is needed to get the texture into the given state, that transition
    /// is returned.
    pub fn set_single(
        &mut self,
        texture: &Arc<Texture>,
        selector: TextureSelector,
        new_state: TextureUses,
    ) -> Drain<'_, PendingTransition<TextureUses>> {
        let index = texture.tracker_index().as_usize();

        self.allow_index(index);

        self.tracker_assert_in_bounds(index);

        let start_state_provider = TextureStateProvider::Selector {
            selector,
            state: new_state,
        };
        unsafe {
            barrier(
                &texture.full_range,
                &self.current_state_set,
                index,
                start_state_provider.clone(),
                &mut self.temp,
                self.ordered_uses_mask,
            )
        };
        unsafe {
            update(
                &texture.full_range,
                &mut self.current_state_set,
                index,
                start_state_provider,
            )
        };
        self.note_set(index);

        self.temp.drain(..)
    }

    /// Sets the given state for all texture in the given tracker.
    ///
    /// If a transition is needed to get the texture into the needed state,
    /// those transitions are returned.
    pub fn set_from_tracker_and_drain_transitions<'a, 'b: 'a>(
        &'a mut self,
        tracker: &'a TextureTracker,
        snatch_guard: &'b SnatchGuard<'b>,
    ) -> Vec<TextureBarrier<'a, dyn hal::DynTexture>> {
        // The groups whose settled entries are gone, and the device's own
        // record of them with them.
        self.settled.retain(|s| s.group.strong_count() > 0);
        let mut set = 0;
        for index in tracker.metadata.owned_indices() {
            set += 1;
            self.tracker_assert_in_bounds(index);

            let start_state_provider = TextureStateProvider::TextureSet {
                set: &tracker.start_set,
            };
            let end_state_provider = TextureStateProvider::TextureSet {
                set: &tracker.end_set,
            };
            unsafe {
                let texture_selector = &tracker.metadata.get_resource_unchecked(index).full_range;
                barrier(
                    texture_selector,
                    &self.current_state_set,
                    index,
                    start_state_provider,
                    &mut self.temp,
                    self.ordered_uses_mask,
                );
                update(
                    texture_selector,
                    &mut self.current_state_set,
                    index,
                    end_state_provider,
                );
            }
            self.note_set(index);
        }
        count_submitted_sets(set);

        let mut barriers: Vec<TextureBarrier<'a, dyn hal::DynTexture>> = self
            .temp
            .drain(..)
            .map(|pending| {
                let tex = unsafe { tracker.metadata.get_resource_unchecked(pending.id as _) };
                let tex = tex.try_raw(snatch_guard).unwrap();
                pending.into_hal(tex)
            })
            .collect();

        // The textures the command buffer's groups hold with no entry of
        // their own stand at the group's usage for all of it.
        for (group, usage) in tracker.taken_groups() {
            self.settle_group(group, usage, |index| tracker.metadata.contains(index));
            let views = &group.used.views;
            barriers.extend(self.temp.drain(..).map(|pending| {
                let index = pending.id as usize;
                let view = &views.views_of(index)[0].0;
                let tex = view.parent.try_raw(snatch_guard).unwrap();
                pending.into_hal(tex)
            }));
        }
        barriers
    }

    /// Sets the given state for all textures in the given UsageScope.
    ///
    /// If a transition is needed to get the textures into the needed state,
    /// those transitions are returned.
    pub fn set_from_usage_scope_and_drain_transitions<'a, 'b: 'a>(
        &'a mut self,
        scope: &'a TextureUsageScope,
        snatch_guard: &'b SnatchGuard<'b>,
    ) -> impl Iterator<Item = TextureBarrier<'a, dyn hal::DynTexture>> {
        debug_assert!(scope.deferred.is_empty());
        for index in scope.metadata.owned_indices() {
            self.tracker_assert_in_bounds(index);

            let start_state_provider = TextureStateProvider::TextureSet { set: &scope.set };
            unsafe {
                let texture_selector = &scope.metadata.get_resource_unchecked(index).full_range;
                barrier(
                    texture_selector,
                    &self.current_state_set,
                    index,
                    start_state_provider.clone(),
                    &mut self.temp,
                    self.ordered_uses_mask,
                );
                update(
                    texture_selector,
                    &mut self.current_state_set,
                    index,
                    start_state_provider,
                );
            }
            self.note_set(index);
        }

        self.temp.drain(..).map(|pending| {
            let tex = unsafe { scope.metadata.get_resource_unchecked(pending.id as _) };
            let tex = tex.try_raw(snatch_guard).unwrap();
            pending.into_hal(tex)
        })
    }
}

impl TextureTrackerSetSingle for DeviceTextureTracker {
    fn set_single(
        &mut self,
        texture: &Arc<Texture>,
        selector: TextureSelector,
        new_state: TextureUses,
    ) -> Drain<'_, PendingTransition<TextureUses>> {
        self.set_single(texture, selector, new_state)
    }
}

/// An iterator adapter that can store two different iterator types.
#[derive(Clone)]
enum EitherIter<L, R> {
    Left(L),
    Right(R),
}

impl<L, R, D> Iterator for EitherIter<L, R>
where
    L: Iterator<Item = D>,
    R: Iterator<Item = D>,
{
    type Item = D;

    fn next(&mut self) -> Option<Self::Item> {
        match *self {
            EitherIter::Left(ref mut inner) => inner.next(),
            EitherIter::Right(ref mut inner) => inner.next(),
        }
    }
}

/// Container that signifies storing both different things
/// if there is a single state or many different states
/// involved in the operation.
#[derive(Debug, Clone)]
enum SingleOrManyStates<S, M> {
    Single(S),
    Many(M),
}

/// A source of texture state.
#[derive(Clone)]
enum TextureStateProvider<'a> {
    /// Comes directly from a single state.
    KnownSingle { state: TextureUses },
    /// Comes from a selector and a single state.
    Selector {
        selector: TextureSelector,
        state: TextureUses,
    },
    /// Comes from another texture set.
    TextureSet { set: &'a TextureStateSet },
}
impl<'a> TextureStateProvider<'a> {
    /// Convenience function turning `Option<Selector>` into this enum.
    fn from_option(selector: Option<TextureSelector>, state: TextureUses) -> Self {
        match selector {
            Some(selector) => Self::Selector { selector, state },
            None => Self::KnownSingle { state },
        }
    }

    /// Get the state provided by this.
    ///
    /// # Panics
    ///
    /// Panics if texture_selector is None and this uses a Selector source.
    ///
    /// # Safety
    ///
    /// - The index must be in bounds of the state set if this uses an TextureSet source.
    #[inline(always)]
    unsafe fn get_state(
        self,
        texture_selector: Option<&TextureSelector>,
        index: usize,
    ) -> SingleOrManyStates<
        TextureUses,
        impl Iterator<Item = (TextureSelector, TextureUses)> + Clone + 'a,
    > {
        match self {
            TextureStateProvider::KnownSingle { state } => SingleOrManyStates::Single(state),
            TextureStateProvider::Selector { selector, state } => {
                // We check if the selector given is actually for the full resource,
                // and if it is we promote to a simple state. This allows upstream
                // code to specify selectors willy nilly, and all that are really
                // single states are promoted here.
                if *texture_selector.unwrap() == selector {
                    SingleOrManyStates::Single(state)
                } else {
                    SingleOrManyStates::Many(EitherIter::Left(iter::once((selector, state))))
                }
            }
            TextureStateProvider::TextureSet { set } => match unsafe { set.get_unchecked(index) } {
                SingleOrManyStates::Single(single) => SingleOrManyStates::Single(single),
                SingleOrManyStates::Many(complex) => {
                    SingleOrManyStates::Many(EitherIter::Right(complex.to_selector_state_iter()))
                }
            },
        }
    }
}

/// Does an insertion operation if the index isn't tracked
/// in the current metadata, otherwise merges the given state
/// with the current state. If the merging would cause
/// a conflict, returns that usage conflict.
///
/// # Safety
///
/// Indexes must be valid indexes into all arrays passed in
/// to this function, either directly or via metadata or provider structs.
#[inline(always)]
unsafe fn insert_or_merge(
    texture_selector: &TextureSelector,
    current_state_set: &mut TextureStateSet,
    resource_metadata: &mut ResourceMetadata<Arc<Texture>>,
    index: usize,
    state_provider: TextureStateProvider<'_>,
    metadata_provider: ResourceMetadataProvider<'_, Arc<Texture>>,
) -> Result<(), ResourceUsageCompatibilityError> {
    let currently_owned = unsafe { resource_metadata.contains_unchecked(index) };

    if !currently_owned {
        unsafe {
            insert(
                Some(texture_selector),
                None,
                current_state_set,
                resource_metadata,
                index,
                state_provider,
                None,
                metadata_provider,
            )
        };
        return Ok(());
    }

    unsafe {
        merge(
            texture_selector,
            current_state_set,
            index,
            state_provider,
            metadata_provider,
        )
    }
}

/// If the resource isn't tracked
/// - Inserts the given resource.
/// - Uses the `start_state_provider` to populate `start_states`
/// - Uses either `end_state_provider` or `start_state_provider`
///   to populate `current_states`.
///
/// If the resource is tracked
/// - Inserts barriers from the state in `current_states`
///   to the state provided by `start_state_provider`.
/// - Uses the `start_state_provider` to populate `start_states`
///   for the subresources that `current_states` does not know yet.
/// - Updates the `current_states` with either the state from
///   `end_state_provider` or `start_state_provider`.
///
/// Any barriers are added to the barrier vector.
///
/// # Safety
///
/// Indexes must be valid indexes into all arrays passed in
/// to this function, either directly or via metadata or provider structs.
#[inline(always)]
unsafe fn insert_or_barrier_update(
    texture_selector: &TextureSelector,
    start_state: Option<&mut TextureStateSet>,
    current_state_set: &mut TextureStateSet,
    resource_metadata: &mut ResourceMetadata<Arc<Texture>>,
    index: usize,
    start_state_provider: TextureStateProvider<'_>,
    end_state_provider: Option<TextureStateProvider<'_>>,
    metadata_provider: ResourceMetadataProvider<'_, Arc<Texture>>,
    barriers: &mut Vec<PendingTransition<TextureUses>>,
    ordered_uses_mask: TextureUses,
) {
    let currently_owned = unsafe { resource_metadata.contains_unchecked(index) };

    if !currently_owned {
        unsafe {
            insert(
                Some(texture_selector),
                start_state,
                current_state_set,
                resource_metadata,
                index,
                start_state_provider,
                end_state_provider,
                metadata_provider,
            )
        };
        return;
    }

    let update_state_provider = end_state_provider.unwrap_or_else(|| start_state_provider.clone());
    unsafe {
        barrier(
            texture_selector,
            current_state_set,
            index,
            start_state_provider.clone(),
            barriers,
            ordered_uses_mask,
        )
    };
    if let Some(start_state) = start_state {
        unsafe {
            backfill_start_state(
                texture_selector,
                start_state,
                current_state_set,
                index,
                start_state_provider,
            )
        };
    }
    unsafe {
        update(
            texture_selector,
            current_state_set,
            index,
            update_state_provider,
        )
    };
}

/// Records the first use of the subresources that the tracker learns about in
/// this operation.
///
/// A subresource is new to the tracker if `current_state_set` holds `UNKNOWN`
/// for it. The state to record comes from `start_state_provider`, which must be
/// the first use of the incoming operation, not its last use.
///
/// Must run before [`update`], because `current_state_set` must still hold the
/// state from before the incoming operation.
///
/// # Safety
///
/// The `index` must be in bounds of every set passed in, either directly or via
/// the provider struct.
#[inline(always)]
unsafe fn backfill_start_state(
    texture_selector: &TextureSelector,
    start_state_set: &mut TextureStateSet,
    current_state_set: &TextureStateSet,
    index: usize,
    start_state_provider: TextureStateProvider<'_>,
) {
    // Only a complex state can hold UNKNOWN. A simple state means the tracker
    // already knows a state for every subresource.
    let SingleOrManyStates::Many(current_complex) =
        (unsafe { current_state_set.get_unchecked(index) })
    else {
        return;
    };
    let SingleOrManyStates::Many(start_complex) =
        (unsafe { start_state_set.get_mut_unchecked(index) })
    else {
        return;
    };

    let mut record = |mip_id: usize, layers: &core::ops::Range<u32>, state: TextureUses| {
        strict_assert!(mip_id < start_complex.mips.len());

        let start_mip = unsafe { start_complex.mips.get_unchecked_mut(mip_id) };

        for &mut (_, ref mut start_state) in start_mip.isolate(layers, TextureUses::UNKNOWN) {
            strict_assert_eq!(*start_state, TextureUses::UNKNOWN);
            *start_state = state;
        }

        start_mip.coalesce();
    };

    match unsafe { start_state_provider.get_state(Some(texture_selector), index) } {
        SingleOrManyStates::Single(new_state) => {
            for (mip_id, mip) in current_complex.mips.iter().enumerate() {
                for &(ref layers, current_layer_state) in mip.iter() {
                    if current_layer_state == TextureUses::UNKNOWN {
                        record(mip_id, layers, new_state);
                    }
                }
            }
        }
        SingleOrManyStates::Many(state_iter) => {
            for (selector, new_state) in state_iter {
                if new_state == TextureUses::UNKNOWN {
                    // We know nothing new.
                    continue;
                }

                for mip_id in selector.mips {
                    let mip_id = mip_id as usize;
                    strict_assert!(mip_id < current_complex.mips.len());

                    let mip = unsafe { current_complex.mips.get_unchecked(mip_id) };

                    for (layers, &current_layer_state) in mip.iter_filter(&selector.layers) {
                        if current_layer_state == TextureUses::UNKNOWN {
                            record(mip_id, &layers, new_state);
                        }
                    }
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn insert<T: Clone>(
    texture_selector: Option<&TextureSelector>,
    start_state: Option<&mut TextureStateSet>,
    end_state: &mut TextureStateSet,
    resource_metadata: &mut ResourceMetadata<T>,
    index: usize,
    start_state_provider: TextureStateProvider<'_>,
    end_state_provider: Option<TextureStateProvider<'_>>,
    metadata_provider: ResourceMetadataProvider<'_, T>,
) {
    let start_layers = unsafe { start_state_provider.get_state(texture_selector, index) };
    match start_layers {
        SingleOrManyStates::Single(state) => {
            // This should only ever happen with a wgpu bug, but let's just double
            // check that resource states don't have any conflicts.
            strict_assert_eq!(state.is_invalid(), false);

            if let Some(start_state) = start_state {
                unsafe { start_state.insert_simple_unchecked(index, state) };
            }

            // We only need to insert ourselves the end state if there is no end state provider.
            if end_state_provider.is_none() {
                unsafe { end_state.insert_simple_unchecked(index, state) };
            }
        }
        SingleOrManyStates::Many(state_iter) => {
            let full_range = texture_selector.unwrap().clone();

            let complex =
                unsafe { ComplexTextureState::from_selector_state_iter(full_range, state_iter) };

            if let Some(start_state) = start_state {
                unsafe { start_state.insert_complex_unchecked(index, complex.clone()) };
            }

            // We only need to insert ourselves the end state if there is no end state provider.
            if end_state_provider.is_none() {
                unsafe { end_state.insert_complex_unchecked(index, complex) };
            }
        }
    }

    if let Some(end_state_provider) = end_state_provider {
        match unsafe { end_state_provider.get_state(texture_selector, index) } {
            SingleOrManyStates::Single(state) => {
                // This should only ever happen with a wgpu bug, but let's just double
                // check that resource states don't have any conflicts.
                strict_assert_eq!(state.is_invalid(), false);

                // We only need to insert into the end, as there is guaranteed to be
                // a start state provider.
                unsafe { end_state.insert_simple_unchecked(index, state) };
            }
            SingleOrManyStates::Many(state_iter) => {
                let full_range = texture_selector.unwrap().clone();

                let complex = unsafe {
                    ComplexTextureState::from_selector_state_iter(full_range, state_iter)
                };

                // We only need to insert into the end, as there is guaranteed to be
                // a start state provider.
                unsafe { end_state.insert_complex_unchecked(index, complex) };
            }
        }
    }

    unsafe {
        let resource = metadata_provider.get(index);
        resource_metadata.insert(index, resource.clone());
    }
}

#[inline(always)]
unsafe fn merge(
    texture_selector: &TextureSelector,
    current_state_set: &mut TextureStateSet,
    index: usize,
    state_provider: TextureStateProvider<'_>,
    metadata_provider: ResourceMetadataProvider<'_, Arc<Texture>>,
) -> Result<(), ResourceUsageCompatibilityError> {
    let current_state = unsafe { current_state_set.get_mut_unchecked(index) };

    let new_state = unsafe { state_provider.get_state(Some(texture_selector), index) };

    match (current_state, new_state) {
        (SingleOrManyStates::Single(current_simple), SingleOrManyStates::Single(new_simple)) => {
            let merged_state = *current_simple | new_simple;

            if merged_state.is_invalid() {
                return Err(ResourceUsageCompatibilityError::from_texture(
                    unsafe { metadata_provider.get(index) },
                    texture_selector.clone(),
                    *current_simple,
                    new_simple,
                ));
            }

            *current_simple = merged_state;
        }
        (SingleOrManyStates::Single(current_simple), SingleOrManyStates::Many(new_many)) => {
            // Because we are now demoting this simple state to a complex state,
            // we actually need to make a whole new complex state for us to use
            // as there wasn't one before.
            let mut new_complex = unsafe {
                ComplexTextureState::from_selector_state_iter(
                    texture_selector.clone(),
                    iter::once((texture_selector.clone(), *current_simple)),
                )
            };

            for (selector, new_state) in new_many {
                let merged_state = *current_simple | new_state;

                if merged_state.is_invalid() {
                    return Err(ResourceUsageCompatibilityError::from_texture(
                        unsafe { metadata_provider.get(index) },
                        selector,
                        *current_simple,
                        new_state,
                    ));
                }

                for mip in
                    &mut new_complex.mips[selector.mips.start as usize..selector.mips.end as usize]
                {
                    for &mut (_, ref mut current_layer_state) in
                        mip.isolate(&selector.layers, TextureUses::UNKNOWN)
                    {
                        *current_layer_state = merged_state;
                    }

                    mip.coalesce();
                }
            }

            unsafe { current_state_set.make_complex_unchecked(index, new_complex) };
        }
        (SingleOrManyStates::Many(current_complex), SingleOrManyStates::Single(new_simple)) => {
            for (mip_id, mip) in current_complex.mips.iter_mut().enumerate() {
                let mip_id = mip_id as u32;

                for &mut (ref layers, ref mut current_layer_state) in mip.iter_mut() {
                    let merged_state = *current_layer_state | new_simple;

                    // Once we remove unknown, this will never be empty, as
                    // simple states are never unknown.
                    let merged_state = merged_state - TextureUses::UNKNOWN;

                    if merged_state.is_invalid() {
                        return Err(ResourceUsageCompatibilityError::from_texture(
                            unsafe { metadata_provider.get(index) },
                            TextureSelector {
                                mips: mip_id..mip_id + 1,
                                layers: layers.clone(),
                            },
                            *current_layer_state,
                            new_simple,
                        ));
                    }

                    *current_layer_state = merged_state;
                }

                mip.coalesce();
            }
        }
        (SingleOrManyStates::Many(current_complex), SingleOrManyStates::Many(new_many)) => {
            for (selector, new_state) in new_many {
                for mip_id in selector.mips {
                    strict_assert!((mip_id as usize) < current_complex.mips.len());

                    let mip = unsafe { current_complex.mips.get_unchecked_mut(mip_id as usize) };

                    for &mut (ref layers, ref mut current_layer_state) in
                        mip.isolate(&selector.layers, TextureUses::UNKNOWN)
                    {
                        let merged_state = *current_layer_state | new_state;
                        let merged_state = merged_state - TextureUses::UNKNOWN;

                        if merged_state.is_empty() {
                            // We know nothing about this state, lets just move on.
                            continue;
                        }

                        if merged_state.is_invalid() {
                            return Err(ResourceUsageCompatibilityError::from_texture(
                                unsafe { metadata_provider.get(index) },
                                TextureSelector {
                                    mips: mip_id..mip_id + 1,
                                    layers: layers.clone(),
                                },
                                *current_layer_state,
                                new_state,
                            ));
                        }
                        *current_layer_state = merged_state;
                    }

                    mip.coalesce();
                }
            }
        }
    }
    Ok(())
}

#[inline(always)]
unsafe fn barrier(
    texture_selector: &TextureSelector,
    current_state_set: &TextureStateSet,
    index: usize,
    state_provider: TextureStateProvider<'_>,
    barriers: &mut Vec<PendingTransition<TextureUses>>,
    ordered_uses_mask: TextureUses,
) {
    let current_state = unsafe { current_state_set.get_unchecked(index) };

    let new_state = unsafe { state_provider.get_state(Some(texture_selector), index) };

    match (current_state, new_state) {
        (SingleOrManyStates::Single(current_simple), SingleOrManyStates::Single(new_simple)) => {
            if skip_barrier_ignore_texture_flags(current_simple, ordered_uses_mask, new_simple) {
                return;
            }

            barriers.push(PendingTransition {
                id: index as _,
                selector: texture_selector.clone(),
                usage: hal::StateTransition {
                    from: current_simple,
                    to: new_simple,
                },
            });
        }
        (SingleOrManyStates::Single(current_simple), SingleOrManyStates::Many(new_many)) => {
            for (selector, new_state) in new_many {
                if new_state == TextureUses::UNKNOWN {
                    continue;
                }

                if skip_barrier_ignore_texture_flags(current_simple, ordered_uses_mask, new_state) {
                    continue;
                }

                barriers.push(PendingTransition {
                    id: index as _,
                    selector,
                    usage: hal::StateTransition {
                        from: current_simple,
                        to: new_state,
                    },
                });
            }
        }
        (SingleOrManyStates::Many(current_complex), SingleOrManyStates::Single(new_simple)) => {
            for (mip_id, mip) in current_complex.mips.iter().enumerate() {
                let mip_id = mip_id as u32;

                for &(ref layers, current_layer_state) in mip.iter() {
                    if current_layer_state == TextureUses::UNKNOWN {
                        continue;
                    }

                    if skip_barrier_ignore_texture_flags(
                        current_layer_state,
                        ordered_uses_mask,
                        new_simple,
                    ) {
                        continue;
                    }

                    barriers.push(PendingTransition {
                        id: index as _,
                        selector: TextureSelector {
                            mips: mip_id..mip_id + 1,
                            layers: layers.clone(),
                        },
                        usage: hal::StateTransition {
                            from: current_layer_state,
                            to: new_simple,
                        },
                    });
                }
            }
        }
        (SingleOrManyStates::Many(current_complex), SingleOrManyStates::Many(new_many)) => {
            for (selector, new_state) in new_many {
                for mip_id in selector.mips {
                    strict_assert!((mip_id as usize) < current_complex.mips.len());

                    let mip = unsafe { current_complex.mips.get_unchecked(mip_id as usize) };

                    for (layers, current_layer_state) in mip.iter_filter(&selector.layers) {
                        if *current_layer_state == TextureUses::UNKNOWN
                            || new_state == TextureUses::UNKNOWN
                        {
                            continue;
                        }

                        if skip_barrier_ignore_texture_flags(
                            *current_layer_state,
                            ordered_uses_mask,
                            new_state,
                        ) {
                            continue;
                        }

                        barriers.push(PendingTransition {
                            id: index as _,
                            selector: TextureSelector {
                                mips: mip_id..mip_id + 1,
                                layers,
                            },
                            usage: hal::StateTransition {
                                from: *current_layer_state,
                                to: new_state,
                            },
                        });
                    }
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn update(
    texture_selector: &TextureSelector,
    current_state_set: &mut TextureStateSet,
    index: usize,
    state_provider: TextureStateProvider<'_>,
) {
    let current_state = unsafe { current_state_set.get_mut_unchecked(index) };

    let new_state = unsafe { state_provider.get_state(Some(texture_selector), index) };

    match (current_state, new_state) {
        (SingleOrManyStates::Single(current_simple), SingleOrManyStates::Single(new_simple)) => {
            *current_simple = new_simple;
        }
        (SingleOrManyStates::Single(current_simple), SingleOrManyStates::Many(new_many)) => {
            // Because we are now demoting this simple state to a complex state,
            // we actually need to make a whole new complex state for us to use
            // as there wasn't one before.
            let mut new_complex = unsafe {
                ComplexTextureState::from_selector_state_iter(
                    texture_selector.clone(),
                    iter::once((texture_selector.clone(), *current_simple)),
                )
            };

            for (selector, mut new_state) in new_many {
                if new_state == TextureUses::UNKNOWN {
                    new_state = *current_simple;
                }
                for mip in
                    &mut new_complex.mips[selector.mips.start as usize..selector.mips.end as usize]
                {
                    for &mut (_, ref mut current_layer_state) in
                        mip.isolate(&selector.layers, TextureUses::UNKNOWN)
                    {
                        *current_layer_state = new_state;
                    }

                    mip.coalesce();
                }
            }

            unsafe { current_state_set.make_complex_unchecked(index, new_complex) };
        }
        (SingleOrManyStates::Many(_), SingleOrManyStates::Single(new_single)) => {
            unsafe { current_state_set.make_simple_unchecked(index, new_single) };
        }
        (SingleOrManyStates::Many(current_complex), SingleOrManyStates::Many(new_many)) => {
            for (selector, new_state) in new_many {
                if new_state == TextureUses::UNKNOWN {
                    // We know nothing new
                    continue;
                }

                for mip_id in selector.mips {
                    let mip_id = mip_id as usize;
                    strict_assert!(mip_id < current_complex.mips.len());

                    let mip = unsafe { current_complex.mips.get_unchecked_mut(mip_id) };

                    for &mut (_, ref mut current_layer_state) in
                        mip.isolate(&selector.layers, TextureUses::UNKNOWN)
                    {
                        *current_layer_state = new_state;
                    }

                    mip.coalesce();
                }
            }
        }
    }
}
