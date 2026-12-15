//! A process-wide observer of the stretches in which naga builds a module, its
//! validation, or a module with its overrides resolved.

use once_cell::race::OnceRef;

/// What naga builds in a stretch reported to a [`BuildObserver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Build {
    /// A front end parsing a shader's source into a module
    /// (`front::wgsl::Frontend::parse`, and the GLSL and SPIR-V front ends'
    /// `parse` where they are built).
    Parsing,
    /// A validator being made, or checking a module and building its
    /// [`ModuleInfo`](crate::valid::ModuleInfo) (`valid::Validator::new`,
    /// `validate` and `validate_resolved_overrides`).
    Validating,
    /// A module with its pipeline overrides resolved, made for a backend to
    /// translate (`back::pipeline_constants::process_overrides`).
    ResolvingOverrides,
}

/// Functions called around each stretch in which naga builds something
/// ([`Build`]), installed with [`set_build_observer`]: `begin` on the
/// building thread just before the stretch, and `end` on the same thread once
/// it returns, handed the value `begin` returned. A stretch can hold another
/// (resolving overrides validates the module it makes).
#[derive(Clone, Copy, Debug)]
pub struct BuildObserver {
    /// Called on the building thread just before a stretch. The value it
    /// returns is handed to `end` for that stretch.
    pub begin: fn(Build) -> u64,
    /// Called on the same thread once that stretch returns, with the value
    /// its `begin` returned.
    pub end: fn(u64, Build),
}

static BUILD_OBSERVER: OnceRef<'static, BuildObserver> = OnceRef::new();

/// Installs `observer` for every stretch in which naga builds a module, its
/// validation, or a module with its overrides resolved, in the whole process.
/// The first observer installed stays; answers whether this one was.
///
/// While no observer is installed, a stretch costs one atomic load more.
pub fn set_build_observer(observer: &'static BuildObserver) -> bool {
    BUILD_OBSERVER.set(observer).is_ok()
}

/// Runs `work`, a stretch of `build`, between the installed observer's
/// `begin` and `end`.
#[inline]
pub(crate) fn observed<R>(build: Build, work: impl FnOnce() -> R) -> R {
    let Some(observer) = BUILD_OBSERVER.get() else {
        return work();
    };
    let begun = (observer.begin)(build);
    let out = work();
    (observer.end)(begun, build);
    out
}

#[cfg(all(test, feature = "wgsl-in"))]
mod tests {
    extern crate std;

    use alloc::vec::Vec;
    use core::cell::RefCell;

    use super::{set_build_observer, Build, BuildObserver};

    std::thread_local! {
        static SEEN: RefCell<Vec<(bool, Build)>> = const { RefCell::new(Vec::new()) };
    }

    fn begin(build: Build) -> u64 {
        SEEN.with(|s| s.borrow_mut().push((true, build)));
        3
    }

    fn end(begun: u64, build: Build) {
        assert_eq!(begun, 3, "end is handed what begin returned");
        SEEN.with(|s| s.borrow_mut().push((false, build)));
    }

    static OBSERVER: BuildObserver = BuildObserver { begin, end };

    /// Parsing a shader and validating the module are each reported as a
    /// stretch on the building thread, and the first observer installed
    /// stays.
    #[test]
    fn parsing_and_validating_are_each_a_stretch() {
        assert!(set_build_observer(&OBSERVER));
        assert!(!set_build_observer(&OBSERVER), "the first observer installed stays");
        let module = crate::front::wgsl::parse_str("@compute @workgroup_size(1) fn main() {}")
            .expect("the shader parses");
        let mut validator = crate::valid::Validator::new(
            crate::valid::ValidationFlags::all(),
            crate::valid::Capabilities::empty(),
        );
        validator.validate(&module).expect("the module validates");
        let seen = SEEN.with(|s| s.borrow().clone());
        assert_eq!(
            seen,
            [
                (true, Build::Parsing),
                (false, Build::Parsing),
                (true, Build::Validating),
                (false, Build::Validating),
                (true, Build::Validating),
                (false, Build::Validating),
            ]
        );
    }
}
