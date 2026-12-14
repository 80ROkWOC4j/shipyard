use super::tracking_plan::{Other, Tracked, modified_rows};
use crate::iter::plan::OrBranch;
use crate::iter::{Shiper, Shiperator};
use crate::or::Or;
use crate::{EntityId, Get, IntoIter, View, ViewMut, World};
use alloc::vec::Vec;

/// Returns the storage row of the first candidate `iter` has left in its current segment.
fn first_row<S: Shiperator>(iter: &Shiper<S>) -> usize {
    let segment_start = iter
        .shiperator
        .tracked_segment_start()
        .expect("a tracking filter drives the segment");

    segment_start + iter.cursor.local_index()
}

/// Returns the ids of both halves, in walk order, after consuming the right half first.
fn ids_right_first<S: Shiperator>(left: Shiper<S>, right: Shiper<S>) -> Vec<EntityId> {
    let right_ids: Vec<_> = right.ids().collect();
    let mut ids: Vec<_> = left.ids().collect();
    ids.extend(right_ids);

    ids
}

/// Returns the ids of `rows`.
fn ids_of(ids: &[EntityId], rows: impl IntoIterator<Item = usize>) -> Vec<EntityId> {
    rows.into_iter().map(|row| ids[row]).collect()
}

/// Asserts that a single retained run of 15 chunks, rows 64..1024, is cut at the storage
/// boundary after its 7th chunk, row 512, and that both halves together yield every match once.
#[test]
fn single_long_run() {
    let rows: Vec<_> = (64..1024).step_by(64).collect();
    let (world, ids) = modified_rows(1024, &rows);
    let tracked = world.borrow::<View<'_, Tracked>>().unwrap();

    let (left, right) = tracked.modified().iter().split_remaining();
    let right = right.unwrap();

    assert_eq!(left.cursor.len(), 448);
    assert_eq!(first_row(&right), 512);
    assert_eq!(right.cursor.len(), 512);
    assert_eq!(ids_right_first(left, right), ids_of(&ids, rows));
}

/// Asserts that four retained chunks, each separated from the next by two skipped chunks, are
/// cut at the start of the third one, the second follow-up, leaving two chunks to each half.
#[test]
fn alternating_chunks() {
    let (world, ids) = modified_rows(640, &[0, 192, 384, 576]);
    let tracked = world.borrow::<View<'_, Tracked>>().unwrap();

    let (left, right) = tracked.modified().iter().split_remaining();
    let right = right.unwrap();

    assert_eq!(left.remaining_candidates(), Some(128));
    assert_eq!(first_row(&right), 384);
    assert_eq!(right.remaining_candidates(), Some(128));
    assert_eq!(
        ids_right_first(left, right),
        ids_of(&ids, [0, 192, 384, 576])
    );
}

/// Asserts that once `next` consumed 10 rows of the first chunk, the cut still falls on a
/// storage boundary, row 192, counting the partial chunk as one of the 4 chunks left.
#[test]
fn partially_consumed_chunk() {
    let rows: Vec<_> = (64..320).collect();
    let (world, ids) = modified_rows(384, &rows);
    let tracked = world.borrow::<View<'_, Tracked>>().unwrap();

    let mut iter = tracked.modified().iter();
    assert_eq!(iter.by_ref().take(10).count(), 10);
    let (left, right) = iter.split_remaining();
    let right = right.unwrap();

    assert_eq!(left.cursor.len(), 192 - 74);
    assert_eq!(first_row(&right), 192);
    assert_eq!(ids_right_first(left, right), ids_of(&ids, 74..320));
}

/// Asserts that a run ending with a 3-row final chunk is cut before that chunk.
#[test]
fn short_final_chunk() {
    let (world, ids) = modified_rows(259, &[200, 257]);
    let tracked = world.borrow::<View<'_, Tracked>>().unwrap();

    let (left, right) = tracked.modified().iter().split_remaining();
    let right = right.unwrap();

    assert_eq!(left.cursor.len(), 64);
    assert_eq!(first_row(&right), 256);
    assert_eq!(right.cursor.len(), 3);
    assert_eq!(ids_right_first(left, right), ids_of(&ids, [200, 257]));
}

/// Asserts that a single chunk, whole or partially consumed, has no cut left and isn't split.
#[test]
fn single_chunk() {
    let rows: Vec<_> = (192..256).collect();
    let (world, ids) = modified_rows(256, &rows);
    let tracked = world.borrow::<View<'_, Tracked>>().unwrap();

    let (iter, right) = tracked.modified().iter().split_remaining();
    assert!(right.is_none());
    assert_eq!(iter.ids().collect::<Vec<_>>(), ids_of(&ids, 192..256));

    let mut iter = tracked.modified().iter();
    assert_eq!(iter.by_ref().take(10).count(), 10);
    let (iter, right) = iter.split_remaining();
    assert!(right.is_none());
    assert_eq!(iter.ids().collect::<Vec<_>>(), ids_of(&ids, 202..256));
}

/// Returns a world with 256 entities holding `Tracked` and `Other`, where only row 0's `Tracked`
/// and rows 64, 130 and 200's `Other` are modified.
fn or_world() -> (World, Vec<EntityId>) {
    let mut world = World::new_for_test();
    let ids: Vec<_> = (0..256)
        .map(|i| world.add_entity((Tracked(i), Other)))
        .collect();
    world.clear_all_inserted_and_modified();
    world.run(|_: View<'_, Tracked>| {});

    let (mut tracked, mut other) = world
        .borrow::<(ViewMut<'_, Tracked>, ViewMut<'_, Other>)>()
        .unwrap();
    (&mut tracked).get(ids[0]).unwrap().0 += 0;
    for row in [64, 130, 200] {
        *(&mut other).get(ids[row]).unwrap() = Other;
    }
    drop((tracked, other));

    (world, ids)
}

/// Asserts that an `Or` whose first branch retains one chunk and whose second branch retains a
/// 3 chunks run is cut inside the second branch's follow-up, at its row 128.
#[test]
fn or_follow_up_cut() {
    let (world, ids) = or_world();
    let (tracked, other) = world
        .borrow::<(View<'_, Tracked>, View<'_, Other>)>()
        .unwrap();

    let iter = Or((tracked.modified(), other.modified())).iter();
    let (left, right) = iter.split_remaining();
    let right = right.unwrap();

    assert_eq!(left.remaining_candidates(), Some(128));
    assert_eq!(right.shiperator.branch, OrBranch::B);
    assert_eq!(first_row(&right), 128);
    assert_eq!(
        ids_right_first(left, right),
        ids_of(&ids, [0, 64, 130, 200])
    );
}

/// Asserts that a forced entity slice driving a tracking sailor keeps the ordinary row split.
#[test]
fn forced_untracked_captain() {
    let (world, ids) = modified_rows(259, &[70, 200, 257]);
    let tracked = world.borrow::<View<'_, Tracked>>().unwrap();

    let iter = (&ids[..], tracked.modified()).iter();
    assert_eq!(iter.shiperator.tracked_segment_start(), None);
    let (left, right) = iter.split_remaining();
    let right = right.unwrap();

    assert_eq!(left.cursor.len(), 129);
    assert_eq!(right.cursor.len(), 130);
    assert_eq!(ids_right_first(left, right), ids_of(&ids, [70, 200, 257]));
}

/// Asserts that either half of a split across follow-ups can be dropped first, the other one
/// still yielding its own matches.
#[test]
fn drop_either_half() {
    let (world, ids) = modified_rows(512, &[0, 128, 256, 384]);
    let tracked = world.borrow::<View<'_, Tracked>>().unwrap();

    let (left, right) = tracked.modified().iter().split_remaining();
    drop(left);
    assert_eq!(
        right.unwrap().ids().collect::<Vec<_>>(),
        ids_of(&ids, [256, 384])
    );

    let (left, right) = tracked.modified().iter().split_remaining();
    drop(right);
    assert_eq!(left.ids().collect::<Vec<_>>(), ids_of(&ids, [0, 128]));
}

/// Asserts that mutable items of both halves of a tracked split, held at once, are distinct:
/// writing through all of them changes each matching component exactly once.
#[test]
fn disjoint_mutable_halves() {
    let (world, ids) = modified_rows(512, &[0, 70, 128, 256, 300, 384]);
    let mut tracked = world.borrow::<ViewMut<'_, Tracked>>().unwrap();

    let (left, right) = tracked.modified_mut().iter().split_remaining();
    let mut items: Vec<_> = right.unwrap().collect();
    items.extend(left);
    assert_eq!(items.len(), 6);
    for item in &mut items {
        item.0 += 1000;
    }
    drop(items);

    for (row, &id) in ids.iter().enumerate() {
        let expected = if [0, 70, 128, 256, 300, 384].contains(&row) {
            row + 1000
        } else {
            row
        };
        assert_eq!(tracked[id].0, expected);
    }
}

/// Asserts that the parallel producers, with and without ids, split tracked walks at chunk
/// boundaries: their first split matches `split_remaining`'s, and every consumer yields each
/// match once on 1, 4 and 16 threads.
#[cfg(feature = "parallel")]
#[test]
fn parallel_consumers() {
    use rayon::iter::plumbing::UnindexedProducer;
    use rayon::prelude::*;

    let rows: Vec<_> = (0..4096).step_by(37).collect();
    let (world, ids) = modified_rows(4096, &rows);
    let tracked = world.borrow::<View<'_, Tracked>>().unwrap();
    let mut expected = ids_of(&ids, rows.iter().copied());
    expected.sort_unstable();

    let (left, right) = UnindexedProducer::split(tracked.modified().iter());
    assert_eq!(first_row(&right.unwrap()), 2048);
    assert_eq!(left.cursor.len(), 2048);
    let (left, right) = UnindexedProducer::split(tracked.modified().iter().with_id());
    assert_eq!(first_row(&right.unwrap().0), 2048);
    assert_eq!(left.0.cursor.len(), 2048);

    for threads in [1, 4, 16] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let mut with_id: Vec<_> = tracked
                    .modified()
                    .par_iter()
                    .with_id()
                    .map(|(id, _)| id)
                    .collect();
                with_id.sort_unstable();
                assert_eq!(with_id, expected);

                let mut components: Vec<_> = tracked
                    .modified()
                    .par_iter()
                    .map(|tracked| tracked.0)
                    .collect();
                components.sort_unstable();
                assert_eq!(components, rows);

                assert_eq!(tracked.modified().par_iter().count(), rows.len());
            });
    }
}
