//! Query-local upper bounds from the existing 64-slot tracking timestamps.
//! A candidate slot still needs its normal per-component timestamp/join checks.

use super::TRACKING_CHUNK_SIZE;
use alloc::{boxed::Box, sync::Arc, vec::Vec};

#[derive(Clone)]
pub(crate) enum TrackingPlan {
    Empty,
    Dense { len: usize },
    Sparse(Arc<SparsePlan>),
}

pub(crate) struct SparsePlan {
    ranges: Box<[CandidateRange]>,
    chunk_bits: Box<[usize]>,
    len: usize,
    slots: usize,
}

struct CandidateRange {
    start: usize,
    end: usize,
    /// Number of candidate slots in all preceding ranges.
    prefix: usize,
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
        // An uninspected input stays on the exact dense traversal path.
        if chunk_count > max_chunks {
            return Self::Dense { len };
        }

        let bits = usize::BITS as usize;
        let mut chunk_bits = Vec::new();
        let mut ranges: Vec<CandidateRange> = Vec::new();
        let mut slots = 0;

        for chunk in 0..chunk_count {
            if !candidate(chunk) {
                continue;
            }

            if chunk_bits.is_empty() {
                chunk_bits.resize(chunk_count.div_ceil(bits), 0usize);
            }
            chunk_bits[chunk / bits] |= 1usize << (chunk % bits);

            // The last chunk can be shorter than the others.
            let start = chunk * TRACKING_CHUNK_SIZE;
            let end = (start + TRACKING_CHUNK_SIZE).min(len);
            match ranges.last_mut() {
                Some(previous) if previous.end == start => previous.end = end,
                _ => ranges.push(CandidateRange {
                    start,
                    end,
                    prefix: slots,
                }),
            }
            slots += end - start;
        }

        if slots == 0 {
            return Self::Empty;
        }
        if slots == len {
            return Self::Dense { len };
        }

        Self::Sparse(Arc::new(SparsePlan {
            ranges: ranges.into_boxed_slice(),
            chunk_bits: chunk_bits.into_boxed_slice(),
            len,
            slots,
        }))
    }

    pub(crate) fn next_range(&self, start: usize, end: usize) -> core::ops::Range<usize> {
        let start = self.next_in(start, end);
        if start == end {
            return end..end;
        }
        match self {
            Self::Sparse(plan) => {
                let pos = plan.ranges.partition_point(|range| range.end <= start);
                start..plan.ranges[pos].end.min(end)
            }
            _ => start..end,
        }
    }

    pub(crate) fn split_at(&self, start: usize, end: usize, count: usize) -> usize {
        if count == 0 {
            return start;
        }
        if count == self.count(start, end) {
            return end;
        }
        let rank = self.rank(start) + count;
        match self {
            Self::Sparse(plan) => {
                let pos = plan
                    .ranges
                    .partition_point(|range| range.prefix + range.end - range.start <= rank);
                let range = &plan.ranges[pos];
                range.start + rank - range.prefix
            }
            _ => start + count,
        }
    }

    /// Retained storage rows, as half-open ranges in storage order.
    #[cfg(test)]
    pub(crate) fn ranges(&self) -> Vec<core::ops::Range<usize>> {
        match self {
            Self::Empty => Vec::new(),
            Self::Dense { len } => alloc::vec![0..*len],
            Self::Sparse(plan) => plan
                .ranges
                .iter()
                .map(|range| range.start..range.end)
                .collect(),
        }
    }

    #[inline]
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
            Self::Sparse(plan) => plan.slots,
        }
    }

    #[inline]
    pub(crate) fn next_in(&self, index: usize, end: usize) -> usize {
        if index >= end {
            return end;
        }
        match self {
            Self::Empty => end,
            Self::Dense { .. } => index,
            Self::Sparse(plan) => {
                let end = end.min(plan.len);
                if index >= end {
                    return end;
                }
                let bits = usize::BITS as usize;
                let chunk = index / TRACKING_CHUNK_SIZE;
                let mut word = chunk / bits;
                let last_word = ((end - 1) / TRACKING_CHUNK_SIZE) / bits;
                let mut candidates = plan.chunk_bits[word] & (usize::MAX << (chunk % bits));
                while candidates == 0 {
                    if word == last_word {
                        return end;
                    }
                    word += 1;
                    candidates = plan.chunk_bits[word];
                }
                let next_chunk = word * bits + candidates.trailing_zeros() as usize;
                index.max(next_chunk * TRACKING_CHUNK_SIZE).min(end)
            }
        }
    }

    #[inline]
    fn rank(&self, index: usize) -> usize {
        match self {
            Self::Empty => 0,
            Self::Dense { len, .. } => index.min(*len),
            Self::Sparse(plan) => {
                let pos = plan.ranges.partition_point(|range| range.end <= index);
                plan.ranges.get(pos).map_or(plan.slots, |range| {
                    range.prefix + index.saturating_sub(range.start)
                })
            }
        }
    }

    #[inline]
    pub(crate) fn count(&self, start: usize, end: usize) -> usize {
        self.rank(end) - self.rank(start)
    }
}

#[cfg(test)]
// Single retained ranges are the expected plans, not mistyped arrays.
#[allow(clippy::single_range_in_vec_init)]
mod tests {
    use super::*;

    #[test]
    fn coverage_and_split_match_candidate_slots_for_every_subrange() {
        let len = 257;
        for mask in 0..32 {
            let plan = TrackingPlan::build(len, |chunk| mask & (1 << chunk) != 0);
            let candidate: Vec<_> = (0..len).filter(|i| mask & (1 << (i / 64)) != 0).collect();
            let mut actual = Vec::new();
            let mut index = 0;
            while index < len {
                let range = plan.next_range(index, len);
                assert!(index <= range.start && range.start <= range.end && range.end <= len);
                assert!(!range.is_empty() || range.end == len);
                actual.extend(range.clone());
                index = range.end;
            }
            assert_eq!(actual, candidate);
            for start in [0, 1, 63, 64, 65, 127, 128, 192, 256] {
                for end in [64, 127, 128, 191, 192, 256, 257] {
                    if end <= start {
                        continue;
                    }
                    let expected = candidate.iter().filter(|&&i| start <= i && i < end).count();
                    assert_eq!(plan.count(start, end), expected);
                    if expected > 1 {
                        let split = plan.split_at(start, end, expected / 2);
                        assert!(start < split && split < end);
                        assert_eq!(plan.count(start, split), expected / 2);
                        assert_eq!(plan.count(split, end), expected - expected / 2);
                    }
                }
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
    fn bitmap_word_boundaries_keep_counts_and_split_coverage() {
        let word_slots = usize::BITS as usize * 64;
        let len = word_slots * 3 + 7;
        let chunks = [
            0,
            usize::BITS as usize - 1,
            usize::BITS as usize,
            usize::BITS as usize * 3,
        ];
        let plan = TrackingPlan::build(len, |chunk| chunks.contains(&chunk));
        let candidate: Vec<_> = (0..len).filter(|i| chunks.contains(&(i / 64))).collect();
        for end in [
            0,
            1,
            63,
            64,
            word_slots - 1,
            word_slots,
            word_slots + 1,
            len - 1,
            len,
        ] {
            assert_eq!(
                plan.count(0, end),
                candidate.iter().filter(|&&i| i < end).count()
            );
        }
        let split = plan.split_at(0, len, candidate.len() / 2);
        assert_eq!(plan.count(0, split), candidate.len() / 2);
    }

    #[test]
    fn bounded_sparse_scan_keeps_partial_chunks_and_bitmap_word_boundaries() {
        let word_slots = usize::BITS as usize * TRACKING_CHUNK_SIZE;
        let len = word_slots * 3 + 7;
        let chunks = [0, usize::BITS as usize, usize::BITS as usize * 3];
        let plan = TrackingPlan::build(len, |chunk| chunks.contains(&chunk));
        assert!(matches!(plan, TrackingPlan::Sparse(_)));
        let boundaries = [
            0,
            1,
            63,
            64,
            word_slots - 1,
            word_slots,
            word_slots + 1,
            word_slots * 2,
            len - 1,
            len,
        ];
        for start in boundaries {
            for end in boundaries.into_iter().filter(|&end| end >= start) {
                let expected = (start..end)
                    .find(|i| chunks.contains(&(i / TRACKING_CHUNK_SIZE)))
                    .unwrap_or(end);
                assert_eq!(plan.next_in(start, end), expected, "{start}..{end}");
            }
        }
        assert_eq!(TrackingPlan::Empty.next_in(0, 64), 64);
        assert_eq!(TrackingPlan::Dense { len }.next_in(64, 64), 64);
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
            assert_eq!(plan.count(0, len), len);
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
        assert_eq!(plan.next_in(0, len), 49_984);
        assert_eq!(plan.count(0, len), 16);
        assert!(TrackingPlan::build_with_budget(0, 0, |_| unreachable!()).is_empty());
    }
}
