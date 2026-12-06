//! Query-local upper bounds from the existing 64-slot tracking timestamps.
//! A candidate slot still needs its normal per-component timestamp/join checks.

use super::TRACKING_CHUNK_SIZE;
use alloc::vec::Vec;
use core::ops::Range;

/// Storage rows a tracking filter can match, from its 64-row chunk summaries.
pub(crate) enum TrackingPlan {
    /// No row can match.
    Empty,
    /// Every row of the `len` rows storage is retained.
    Dense { len: usize },
    /// Some rows are retained.
    ///
    /// `first` followed by `rest` are nonempty ranges, in storage order, and separated by at least
    /// one rejected chunk. `rows` is the sum of their lengths, smaller than the storage's length.
    ///
    /// `rest` doesn't allocate when a single run is retained.
    Sparse {
        first: Range<usize>,
        rest: Vec<Range<usize>>,
        rows: usize,
    },
}

impl TrackingPlan {
    #[cfg(test)]
    pub(crate) fn build(len: usize, candidate: impl FnMut(usize) -> bool) -> Self {
        Self::build_with_budget(len, usize::MAX, candidate)
    }

    /// Builds the plan of a `len` rows storage, retaining each chunk `candidate` accepts.
    ///
    /// `candidate` must return true for missing/uncertain chunk metadata.
    /// It's called once per chunk, in order, unless the storage has more than `max_chunks`
    /// chunks. That storage isn't inspected and keeps its full length.
    pub(crate) fn build_with_budget(
        len: usize,
        max_chunks: usize,
        mut candidate: impl FnMut(usize) -> bool,
    ) -> Self {
        let chunk_count = len.div_ceil(TRACKING_CHUNK_SIZE);
        if chunk_count == 0 {
            return Self::Empty;
        }
        // This guard precedes all metadata reads and allocations.
        // An uninspected input keeps every row.
        if chunk_count > max_chunks {
            return Self::Dense { len };
        }

        // We keep the first run inline so zero or one run never allocates,
        // `rest` only allocates once a second disjoint run shows up.
        let mut first: Option<Range<usize>> = None;
        let mut rest: Vec<Range<usize>> = Vec::new();
        let mut rows = 0;

        for chunk in 0..chunk_count {
            if !candidate(chunk) {
                continue;
            }

            // The last chunk can be shorter than the others.
            let start = chunk * TRACKING_CHUNK_SIZE;
            let end = (start + TRACKING_CHUNK_SIZE).min(len);
            rows += end - start;

            let Some(first) = &mut first else {
                first = Some(start..end);
                continue;
            };

            let previous = rest.last_mut().unwrap_or(first);
            if previous.end == start {
                previous.end = end;
            } else {
                rest.push(start..end);
            }
        }

        let Some(first) = first else {
            return Self::Empty;
        };
        if rows == len {
            return Self::Dense { len };
        }

        Self::Sparse { first, rest, rows }
    }

    /// Retained storage rows, as half-open ranges in storage order.
    #[cfg(test)]
    pub(crate) fn ranges(&self) -> Vec<Range<usize>> {
        match self {
            Self::Empty => Vec::new(),
            Self::Dense { len } => alloc::vec![0..*len],
            Self::Sparse { first, rest, .. } => {
                let mut ranges = alloc::vec![first.clone()];
                ranges.extend_from_slice(rest);

                ranges
            }
        }
    }

    #[inline]
    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    /// Number of rows in the retained ranges.
    ///
    /// It's an upper bound on the number of items the plan's storage can yield.
    #[inline]
    pub(crate) fn retained_rows(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Dense { len } => *len,
            Self::Sparse { rows, .. } => *rows,
        }
    }
}

#[cfg(test)]
// Single retained ranges are the expected plans, not mistyped arrays.
#[allow(clippy::single_range_in_vec_init)]
mod tests {
    use super::*;

    /// Asserts that, for every subset of the chunks of a 257 rows storage, the retained ranges
    /// hold exactly the rows of the accepted chunks, with adjacent chunks coalesced.
    #[test]
    fn every_chunk_mask() {
        let len = 257;
        for mask in 0..32 {
            let plan = TrackingPlan::build(len, |chunk| mask & (1 << chunk) != 0);
            let expected: Vec<_> = (0..len).filter(|i| mask & (1 << (i / 64)) != 0).collect();

            let ranges = plan.ranges();
            let rows: Vec<_> = ranges.iter().cloned().flatten().collect();
            assert_eq!(rows, expected);
            assert_eq!(plan.retained_rows(), expected.len());
            for pair in ranges.windows(2) {
                assert!(pair[0].end < pair[1].start);
            }
        }
    }

    #[test]
    fn dense_and_empty_plans_do_not_allocate_ranges() {
        assert!(matches!(
            TrackingPlan::build(0, |_| true),
            TrackingPlan::Empty
        ));
        assert!(matches!(
            TrackingPlan::build(4096, |_| false),
            TrackingPlan::Empty
        ));
        assert!(matches!(
            TrackingPlan::build(4097, |_| true),
            TrackingPlan::Dense { .. }
        ));
    }

    /// Builds a plan for `len` rows and counts the chunk metadata reads.
    fn build_counting(len: usize, candidate: impl Fn(usize) -> bool) -> (TrackingPlan, usize) {
        let mut reads = 0;
        let plan = TrackingPlan::build(len, |chunk| {
            reads += 1;
            candidate(chunk)
        });

        (plan, reads)
    }

    /// Asserts that a storage without rows retains nothing and reads no metadata.
    #[test]
    fn zero_rows() {
        let (plan, reads) = build_counting(0, |_| true);

        assert!(plan.ranges().is_empty());
        assert_eq!(plan.retained_rows(), 0);
        assert_eq!(reads, 0);
    }

    /// Asserts that a storage whose chunks are all old reads each chunk once and retains nothing.
    #[test]
    fn all_old() {
        let (plan, reads) = build_counting(4096, |_| false);

        assert!(plan.is_empty());
        assert!(plan.ranges().is_empty());
        assert_eq!(plan.retained_rows(), 0);
        assert_eq!(reads, 64);
    }

    /// Asserts that a storage whose chunks are all eligible reads each chunk once and keeps
    /// full coverage, costing its length.
    #[test]
    fn all_eligible() {
        let (plan, reads) = build_counting(4096, |_| true);

        assert!(matches!(plan, TrackingPlan::Dense { len: 4096 }));
        assert_eq!(plan.ranges(), [0..4096]);
        assert_eq!(plan.retained_rows(), 4096);
        assert_eq!(reads, 64);
    }

    /// Asserts that the first half of 64 chunks being eligible coalesces into a single range
    /// instead of falling back to the whole storage.
    #[test]
    fn half_prefix() {
        let (plan, reads) = build_counting(4096, |chunk| chunk < 32);

        assert_eq!(plan.ranges(), [0..2048]);
        assert_eq!(plan.retained_rows(), 2048);
        assert_eq!(reads, 64);
    }

    /// Asserts that every other chunk out of 64 being eligible keeps 32 separate ranges.
    #[test]
    fn half_alternating() {
        let (plan, reads) = build_counting(4096, |chunk| chunk % 2 == 0);

        let expected: Vec<_> = (0..32).map(|i| i * 128..i * 128 + 64).collect();
        assert_eq!(plan.ranges(), expected);
        assert_eq!(plan.retained_rows(), 2048);
        assert_eq!(reads, 64);
    }

    /// Asserts that a retained final chunk shorter than 64 rows is clipped to the storage length,
    /// alone or coalesced with the chunk before it.
    #[test]
    fn short_final_chunk() {
        let (plan, _) = build_counting(130, |chunk| chunk == 2);
        assert_eq!(plan.ranges(), [128..130]);
        assert_eq!(plan.retained_rows(), 2);

        let (plan, _) = build_counting(130, |chunk| chunk != 0);
        assert_eq!(plan.ranges(), [64..130]);
        assert_eq!(plan.retained_rows(), 66);
    }

    /// Asserts that a lone run starting after row zero and ending in a short final chunk stays
    /// inline, without allocating any storage for later runs.
    #[test]
    fn lone_run() {
        let plan = TrackingPlan::build(300, |chunk| chunk >= 2);

        let TrackingPlan::Sparse { first, rest, rows } = plan else {
            panic!("a lone partial run is sparse");
        };
        assert_eq!(first, 128..300);
        assert!(rest.is_empty());
        assert_eq!(rest.capacity(), 0);
        assert_eq!(rows, 172);
    }

    /// Asserts that a second disjoint run moves to `rest` while the first one stays inline,
    /// and that a chunk adjacent to the second run extends it.
    #[test]
    fn second_run() {
        let plan = TrackingPlan::build(300, |chunk| chunk == 1 || chunk >= 3);

        let TrackingPlan::Sparse { first, rest, rows } = plan else {
            panic!("two disjoint runs are sparse");
        };
        assert_eq!(first, 64..128);
        assert_eq!(rest, [192..300]);
        assert_eq!(rows, 172);
    }

    /// Asserts that a short final chunk doesn't prevent full coverage.
    #[test]
    fn short_final_chunk_dense() {
        let (plan, _) = build_counting(130, |_| true);

        assert!(matches!(plan, TrackingPlan::Dense { len: 130 }));
        assert_eq!(plan.retained_rows(), 130);
    }

    /// Asserts that an eligible chunk after the point where the previous half-density cutoff
    /// stopped reading is still read and retained as its own range.
    #[test]
    fn late_chunk() {
        let (plan, reads) = build_counting(4096, |chunk| chunk < 32 || chunk == 63);

        assert_eq!(plan.ranges(), [0..2048, 4032..4096]);
        assert_eq!(plan.retained_rows(), 2112);
        assert_eq!(reads, 64);
    }

    #[test]
    fn planning_budget_skips_metadata_and_never_proves_uninspected_inputs_empty() {
        let len = 50_000;
        for max_chunks in [0, 1, 32, 512, 781] {
            let plan = TrackingPlan::build_with_budget(len, max_chunks, |_| {
                panic!("over-budget construction must not read any chunk");
            });
            assert!(matches!(plan, TrackingPlan::Dense { len: 50_000 }));
            assert!(!plan.is_empty());
            assert_eq!(plan.retained_rows(), len);
        }
        let mut reads = 0;
        let plan = TrackingPlan::build_with_budget(len, 782, |_| {
            reads += 1;
            false
        });
        assert!(plan.is_empty());
        assert_eq!(reads, 782);

        let mut reads = 0;
        let plan = TrackingPlan::build_with_budget(len, 782, |chunk| {
            reads += 1;
            chunk == 781
        });
        assert_eq!(reads, 782);
        assert_eq!(plan.ranges(), [49_984..len]);
        assert_eq!(plan.retained_rows(), 16);
        assert!(TrackingPlan::build_with_budget(0, 0, |_| unreachable!()).is_empty());
    }
}
