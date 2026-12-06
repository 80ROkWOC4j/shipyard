use super::plan::{NodeKind, NodeState, PlanBuilder};
use super::{EntityCursor, RawEntityIdAccess, SegmentEntry, SegmentRow, Shiperator};
use crate::{EntityId, sparse_set::tracking_plan::TrackingPlan};

/// A tracking filter over a single window.
pub(crate) trait TrackingFilter: Shiperator {
    /// Returns the storage row of the window's current segment start.
    fn segment_start(&self) -> usize;
}

/// A tracking filter driven by the storage rows its chunk summaries retain.
///
/// As a captain, it only walks the retained rows: its construction installs them as the
/// initial cursor and follow-up segments, see [`retained_entities`].
#[doc(hidden)]
#[derive(Clone)]
pub struct PlannedTracking<S> {
    pub(crate) inner: S,
    /// Number of rows in the retained ranges, 0 proves the filter matches nothing.
    pub(crate) retained_rows: usize,
}

/// Returns the entities of `plan`'s retained rows, along with the storage index of the first one.
///
/// `all` walks every row of the storage `plan` was built for, without follow-ups.\
/// The first range becomes the initial cursor, the filter's window has to start its segment at
/// the returned index. Each later range becomes a follow-up whose row installs the range's
/// start on the filter's single window node.
pub(crate) fn retained_entities(
    plan: &TrackingPlan,
    all: RawEntityIdAccess,
) -> (usize, RawEntityIdAccess) {
    debug_assert!(all.schedule.is_none());
    debug_assert_eq!(all.cursor.local_index(), 0);

    let (first, follow_ups) = match plan {
        TrackingPlan::Empty => return (0, RawEntityIdAccess::empty()),
        TrackingPlan::Dense { .. } => return (0, all),
        TrackingPlan::Sparse { first, rest, .. } => (first, rest),
    };

    let cursor = all.cursor.segment(first.start, first.len());

    // A lone run needs no schedule. We skip the builder, its layout alone would allocate.
    if follow_ups.is_empty() {
        let entities = RawEntityIdAccess {
            cursor,
            schedule: None,
        };

        return (first.start, entities);
    }

    let mut builder = PlanBuilder::new(&[NodeKind::Window]);
    for range in follow_ups {
        let segment = all.cursor.segment(range.start, range.len());
        let row = [NodeState::Window {
            segment_start: range.start,
        }];

        builder.push_segment(segment, &row);
    }

    let entities = RawEntityIdAccess {
        cursor,
        schedule: builder.finish(),
    };

    (first.start, entities)
}

impl<S: TrackingFilter> Shiperator for PlannedTracking<S> {
    type Out = S::Out;
    type Index = S::Index;

    #[inline]
    fn node_count() -> usize {
        S::node_count()
    }
    #[inline]
    fn describe(&self, active: bool, row: &mut SegmentRow) {
        self.inner.describe(active, row);
    }
    #[inline]
    unsafe fn enter_segment(&mut self, entry: &mut SegmentEntry<'_>) {
        // SAFE: The wrapper preserves its filter's layout and segment state.
        unsafe { self.inner.enter_segment(entry) };
    }
    #[inline]
    fn tracked_segment_start(&self) -> Option<usize> {
        Some(self.inner.segment_start())
    }
    #[inline]
    fn sail_time(&self) -> usize {
        self.retained_rows
    }
    #[inline]
    fn is_exact_sized(&self) -> bool {
        false
    }
    #[inline]
    fn has_no_candidates(&self) -> bool {
        self.retained_rows == 0
    }
    #[inline]
    unsafe fn captain_indices_of(
        &self,
        entities: &EntityCursor,
        index: usize,
    ) -> Option<Self::Index> {
        // SAFE: Our caller's cursor and index are the filter's own.
        unsafe { self.inner.captain_indices_of(entities, index) }
    }
    #[inline]
    fn sailor_indices_of(&self, entity: EntityId) -> Option<Self::Index> {
        if self.has_no_candidates() {
            return None;
        }

        self.inner.sailor_indices_of(entity)
    }
    #[inline]
    fn storage_index(index: &Self::Index) -> Option<usize> {
        S::storage_index(index)
    }
    #[inline]
    unsafe fn get_data(&self, index: Self::Index) -> Self::Out {
        // SAFE: The index was resolved by this same filter.
        unsafe { self.inner.get_data(index) }
    }
}
