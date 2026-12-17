//! The device's framebuffer cache: every framebuffer a render pass has begun
//! on, by its render pass and attachments, and the framebuffers each
//! attachment view appears in.

use alloc::vec::Vec;

use ash::vk;
use naga::FastHashMap;

use super::{FramebufferKey, ResourceIdentity};

/// Framebuffers by their key, and the keys naming each attachment view.
///
/// A framebuffer lives until one of its attachment views is destroyed.
/// Destroying a view looks its framebuffers up by the view: a view no
/// framebuffer holds — a sampled texture's view, which is most of what a
/// device destroys — finds none at once. Walking every cached framebuffer and
/// comparing its attachments for each destroyed view held the frames a scene
/// loads in, where thousands of views are released against a cache of every
/// target the renderer has drawn to.
pub(super) struct FramebufferCache<F> {
    by_key: FastHashMap<FramebufferKey, F>,
    by_view: FastHashMap<ResourceIdentity<vk::ImageView>, Vec<FramebufferKey>>,
}

impl<F> Default for FramebufferCache<F> {
    fn default() -> Self {
        Self {
            by_key: FastHashMap::default(),
            by_view: FastHashMap::default(),
        }
    }
}

impl<F: Copy> FramebufferCache<F> {
    /// The framebuffer cached for `key`.
    pub(super) fn get(&self, key: &FramebufferKey) -> Option<F> {
        self.by_key.get(key).copied()
    }

    /// Cache `framebuffer` for `key`, under each view `key` attaches.
    pub(super) fn insert(&mut self, key: FramebufferKey, framebuffer: F) {
        for &view in key.attachment_identities.iter() {
            let keys = self.by_view.entry(view).or_default();
            if !keys.contains(&key) {
                keys.push(key.clone());
            }
        }
        self.by_key.insert(key, framebuffer);
    }

    /// Take every framebuffer that has `view` among its attachments out of
    /// the cache, and forget them under the other views they attach.
    pub(super) fn take_of(&mut self, view: ResourceIdentity<vk::ImageView>) -> Vec<F> {
        let Some(keys) = self.by_view.remove(&view) else {
            return Vec::new();
        };
        let mut taken = Vec::with_capacity(keys.len());
        for key in keys {
            let Some(framebuffer) = self.by_key.remove(&key) else {
                continue;
            };
            taken.push(framebuffer);
            for other in key
                .attachment_identities
                .iter()
                .filter(|&&other| other != view)
            {
                if let Some(others) = self.by_view.get_mut(other) {
                    others.retain(|k| *k != key);
                    if others.is_empty() {
                        self.by_view.remove(other);
                    }
                }
            }
        }
        taken
    }

    /// Take every framebuffer out of the cache.
    pub(super) fn drain(&mut self) -> impl Iterator<Item = F> + '_ {
        self.by_view.clear();
        self.by_key.drain().map(|(_, framebuffer)| framebuffer)
    }

    /// How many framebuffers the cache holds.
    #[cfg(test)]
    fn len(&self) -> usize {
        self.by_key.len()
    }

    /// How many views the cache holds framebuffers under.
    #[cfg(test)]
    fn views(&self) -> usize {
        self.by_view.len()
    }
}

#[cfg(test)]
mod tests {
    use core::marker::PhantomData;

    use arrayvec::ArrayVec;
    use ash::vk::{self, Handle};

    use super::{FramebufferCache, FramebufferKey, ResourceIdentity};

    fn view(id: u64) -> ResourceIdentity<vk::ImageView> {
        ResourceIdentity {
            id,
            _phantom: PhantomData,
        }
    }

    fn key(pass: u64, views: &[u64]) -> FramebufferKey {
        let mut key = FramebufferKey {
            raw_pass: vk::RenderPass::from_raw(pass),
            attachment_identities: ArrayVec::new(),
            attachment_views: ArrayVec::new(),
            extent: wgt::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
        };
        for &id in views {
            key.attachment_identities.push(view(id));
            key.attachment_views.push(vk::ImageView::from_raw(id));
        }
        key
    }

    #[test]
    fn a_view_no_framebuffer_attaches_takes_none_and_leaves_every_framebuffer() {
        let mut cache = FramebufferCache::default();
        for pass in 0..50u64 {
            cache.insert(key(pass, &[1, 2]), pass);
        }
        assert!(cache.take_of(view(99)).is_empty());
        assert_eq!(cache.len(), 50);
        assert_eq!(cache.views(), 2);
    }

    #[test]
    fn a_view_takes_the_framebuffers_naming_it_and_the_other_views_forget_them() {
        let mut cache = FramebufferCache::default();
        cache.insert(key(1, &[10, 11]), 1u32);
        cache.insert(key(2, &[10, 12]), 2);
        cache.insert(key(3, &[11, 12]), 3);

        let mut taken = cache.take_of(view(10));
        taken.sort_unstable();
        assert_eq!(taken, [1, 2]);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.get(&key(3, &[11, 12])), Some(3));
        // Views 11 and 12 still name framebuffer 3, and only that one.
        assert_eq!(cache.take_of(view(11)), [3]);
        assert!(cache.take_of(view(12)).is_empty());
        assert_eq!(cache.views(), 0);
    }

    #[test]
    fn a_view_attached_twice_by_one_framebuffer_names_it_once() {
        let mut cache = FramebufferCache::default();
        cache.insert(key(1, &[5, 5]), 7u32);
        assert_eq!(cache.take_of(view(5)), [7]);
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.views(), 0);
    }

    #[test]
    fn draining_takes_every_framebuffer_and_forgets_every_view() {
        let mut cache = FramebufferCache::default();
        cache.insert(key(1, &[1]), 1u32);
        cache.insert(key(2, &[2]), 2);
        let mut drained: alloc::vec::Vec<u32> = cache.drain().collect();
        drained.sort_unstable();
        assert_eq!(drained, [1, 2]);
        assert_eq!(cache.len(), 0);
        assert!(cache.take_of(view(1)).is_empty());
    }
}
