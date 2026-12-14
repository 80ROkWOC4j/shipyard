use crate::component::Component;
use crate::iter::planned_tracking::retained_entities;
use crate::iter::planner::ConstructionMetadata;
use crate::iter::{IntoShiperator, PlannedTracking, RawEntityIdAccess};
use crate::sparse_set::{FullRawWindow, FullRawWindowMut};
use crate::tracking::{
    Inserted, InsertedOrModified, InsertionOrModificationTracking, InsertionTracking,
    ModificationTracking, Modified,
};
use crate::views::{View, ViewMut};

macro_rules! impl_into_shiperator_tracking {
    ($($type: ident => $capability: ident, $inserted: literal, $modified: literal;)+) => {$(
        impl_into_shiperator_tracking!(@view $type, $capability, $inserted, $modified, &'tmp View<'v, T, Track> => FullRawWindow);
        impl_into_shiperator_tracking!(@view $type, $capability, $inserted, $modified, &'tmp ViewMut<'v, T, Track> => FullRawWindow);
        impl_into_shiperator_tracking!(@view $type, $capability, $inserted, $modified, &'tmp mut ViewMut<'v, T, Track> => FullRawWindowMut);
    )+};
    (@view $type:ident, $capability:ident, $inserted:literal, $modified:literal, $view:ty => $window:ident) => {
        // SAFE: We wrap the view's own results and mark them filtered, they never drive a grouped
        // walk. Our entities are the view's own, restricted to retained rows: the initial cursor
        // matches the segment start we install and each follow-up's row installs its own range's
        // start. The filter only rejects candidates of the view's window, which upholds the rest.
        unsafe impl<'tmp, 'v: 'tmp, T: Component, Track: $capability> IntoShiperator
            for $type<$view>
        {
            type Shiperator = PlannedTracking<$type<$window<'tmp, T, Track>>>;

            #[inline]
            fn planning_len(&self) -> Option<usize> { Some(self.0.len()) }

            #[inline]
            fn into_shiperator(self) -> (Self::Shiperator, RawEntityIdAccess, ConstructionMetadata) {
                self.into_shiperator_with_budget(usize::MAX)
            }

            #[inline]
            fn into_shiperator_with_budget(
                self, max_chunks: usize,
            ) -> (Self::Shiperator, RawEntityIdAccess, ConstructionMetadata) {
                let plan = self.0.sparse_set.tracking_plan::<Track, $inserted, $modified>(
                    self.0.last_insertion, self.0.last_modification, max_chunks,
                );
                let (mut window, all, _) = self.0.into_shiperator();
                let (segment_start, entities) = retained_entities(&plan, all);

                // SAFE: `entities`' initial cursor walks the rows of a retained range of this
                // window's storage, local index `i` holds the entity of row `segment_start + i`,
                // within the storage.
                unsafe { window.set_segment_start(segment_start) };
                let shiperator = PlannedTracking {
                    inner: $type(window),
                    retained_rows: plan.retained_rows(),
                };

                (shiperator, entities, ConstructionMetadata::filtered())
            }

            #[inline]
            fn can_captain() -> bool {
                true
            }

            #[inline]
            fn can_sailor() -> bool {
                true
            }
        }
    };
}

impl_into_shiperator_tracking![
    Inserted => InsertionTracking, true, false;
    Modified => ModificationTracking, false, true;
    InsertedOrModified => InsertionOrModificationTracking, true, true;
];
