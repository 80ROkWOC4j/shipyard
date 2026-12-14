use super::grouping_fixtures::A;
use crate::iter::OneOfTwo;
use crate::iter::plan::{NodeState, OrBranch};
use crate::{Component, EntityId, Get, IntoIter, View, ViewMut, World, track};
use alloc::vec::Vec;

pub(super) struct Tracked(pub(super) usize);
impl Component for Tracked {
    type Tracking = track::All;
}
pub(super) struct Other;
impl Component for Other {
    type Tracking = track::All;
}

#[test]
fn dense_candidates_still_filter_after_splitting() {
    let mut world = World::new_for_test();
    let ids: Vec<_> = (0..4096).map(|i| world.add_entity((Tracked(i),))).collect();
    world
        .borrow::<ViewMut<'_, Tracked>>()
        .unwrap()
        .clear_all_modified();
    {
        let mut tracked = world.borrow::<ViewMut<'_, Tracked>>().unwrap();
        for &id in ids.iter().step_by(64) {
            (&mut tracked).get(id).unwrap().0 += 1;
        }
    }
    let tracked = world.borrow::<View<'_, Tracked>>().unwrap();
    let expected: Vec<_> = ids.iter().step_by(64).copied().collect();
    let mut iter = tracked.modified().iter();
    assert_eq!(iter.next().unwrap().0, 1);
    let (left, right) = iter.split_remaining();
    assert_eq!(
        left.ids().chain(right.unwrap().ids()).collect::<Vec<_>>(),
        expected[1..]
    );
    assert_eq!(
        tracked.modified().iter().ids().collect::<Vec<_>>(),
        expected
    );
    assert_eq!(
        tracked.modified().iter().fold(0, |n, _| n + 1),
        expected.len()
    );
}

#[test]
fn sparse_captain_and_balanced_split() {
    let mut world = World::new_for_test();
    let ids: Vec<_> = (0..4096)
        .map(|i| world.add_entity((A(i), Tracked(i as usize))))
        .collect();
    world.clear_all_inserted_and_modified();
    world.run(|_: View<'_, Tracked>| {});
    {
        let mut tracked = world.borrow::<ViewMut<'_, Tracked>>().unwrap();
        for i in [3840, 4095] {
            (&mut tracked).get(ids[i]).unwrap().0 += 1;
        }
    }
    let (a, tracked) = world.borrow::<(View<'_, A>, View<'_, Tracked>)>().unwrap();
    let iter = (&a, tracked.modified()).iter();
    assert_eq!(iter.shiperator.single_captain, 1);
    assert_eq!(iter.remaining_candidates(), Some(128));
    let (left, right) = iter.split_remaining();
    let right = right.unwrap();
    assert_eq!(left.remaining_candidates(), Some(64));
    assert_eq!(right.remaining_candidates(), Some(64));
    assert_eq!(
        left.ids().chain(right.ids()).collect::<Vec<_>>(),
        [ids[3840], ids[4095]]
    );
    let reversed: Vec<_> = ids.iter().rev().copied().collect();
    let forced = (&reversed[..], tracked.modified()).iter();
    assert_eq!(forced.shiperator.single_captain, 0);
    assert_eq!(forced.remaining_candidates(), Some(ids.len()));
    assert_eq!(forced.ids().collect::<Vec<_>>(), [ids[4095], ids[3840]]);
}

/// Asserts that a tracking filter retaining 128 of its 256 rows captains over a 129-row view.
/// The previous cost added one per retained chunk, 130, and would have picked the view.
#[test]
fn retained_rows_win_captain() {
    let mut world = World::new_for_test();
    let ids: Vec<_> = (0..256)
        .map(|i| {
            if i < 129 {
                world.add_entity((A(i as u32), Tracked(i)))
            } else {
                world.add_entity((Tracked(i),))
            }
        })
        .collect();
    world.clear_all_inserted_and_modified();
    world.run(|_: View<'_, Tracked>| {});
    {
        let mut tracked = world.borrow::<ViewMut<'_, Tracked>>().unwrap();
        for i in [10, 200] {
            (&mut tracked).get(ids[i]).unwrap().0 += 1;
        }
    }
    let (a, tracked) = world.borrow::<(View<'_, A>, View<'_, Tracked>)>().unwrap();

    let iter = (&a, tracked.modified()).iter();
    assert_eq!(iter.shiperator.single_captain, 1);
    assert_eq!(iter.ids().collect::<Vec<_>>(), [ids[10]]);
}

#[test]
fn forced_driver_bounds_planning_and_empty_join() {
    let mut world = World::new_for_test();
    let ids: Vec<_> = (0..4096)
        .map(|i| world.add_entity((A(i), Tracked(i as usize))))
        .collect();
    world.clear_all_inserted_and_modified();
    world.run(|_: View<'_, Tracked>| {});
    let (a, tracked) = world.borrow::<(View<'_, A>, View<'_, Tracked>)>().unwrap();
    // 64 chunks exceed the one-row driver's budget, so no empty proof is built.
    let iter = (&ids[..1], (&a, tracked.modified())).iter();
    assert_eq!(iter.size_hint().1, Some(1));
    assert_eq!(iter.count(), 0);
    // The larger forced driver allows the empty proof even though tracking is a sailor.
    let iter = (&ids[..512], tracked.modified()).iter();
    assert_eq!(iter.size_hint().1, Some(0));
    assert_eq!(iter.count(), 0);
    assert_eq!((!tracked.modified()).iter().count(), ids.len());
    assert_eq!(
        (&a, crate::iter::Optional(&tracked)).iter().count(),
        ids.len()
    );
}

#[test]
fn plans_follow_each_tracking_interval() {
    let mut world = World::new_for_test();
    let ids: Vec<_> = (0..130).map(|i| world.add_entity((Tracked(i),))).collect();
    world.clear_all_inserted_and_modified();
    world.run(|_: View<'_, Tracked>| {});
    assert_eq!(
        world
            .borrow::<View<'_, Tracked>>()
            .unwrap()
            .modified()
            .iter()
            .count(),
        0
    );
    world.borrow::<ViewMut<'_, Tracked>>().unwrap()[ids[129]].0 += 1;
    assert_eq!(
        world
            .borrow::<View<'_, Tracked>>()
            .unwrap()
            .modified()
            .iter()
            .ids()
            .collect::<Vec<_>>(),
        [ids[129]]
    );
    world.clear_all_modified();
    assert_eq!(
        world
            .borrow::<View<'_, Tracked>>()
            .unwrap()
            .modified()
            .iter()
            .count(),
        0
    );
}

#[test]
fn or_splits_weighted_follow_ups_and_omits_empty_branches() {
    let mut world = World::new_for_test();
    let ids: Vec<_> = (0..1300)
        .map(|i| world.add_entity((Tracked(i), Other)))
        .collect();
    world.clear_all_inserted_and_modified();
    world.run(|_: View<'_, Tracked>| {});
    {
        let mut other = world.borrow::<ViewMut<'_, Other>>().unwrap();
        for i in [65, 640, 1299] {
            *(&mut other).get(ids[i]).unwrap() = Other;
        }
    }
    let inserted: Vec<_> = (1300..2600)
        .map(|i| world.add_entity((Tracked(i),)))
        .collect();
    let (tracked, other) = world
        .borrow::<(View<'_, Tracked>, View<'_, Other>)>()
        .unwrap();
    let query = || (tracked.inserted() | other.modified()).iter();
    let expected = inserted
        .iter()
        .copied()
        .chain([ids[65], ids[640], ids[1299]])
        .collect::<Vec<_>>();
    let iter = query();
    // The inserted half is retained as one range instead of the whole storage. It starts at
    // the chunk holding row 1300.
    assert_eq!(iter.cursor.len(), 2600 - 1280);
    assert_eq!(query().ids().collect::<Vec<_>>(), expected);
    // 21 inserted chunks then 3 single chunk follow-ups, the left half keeps 12 chunks.
    let (left, right) = iter.split_remaining();
    let right = right.unwrap();
    assert_eq!(left.remaining_candidates(), Some(12 * 64));
    assert_eq!(
        right.remaining_candidates(),
        Some(2600 - 2048 + 64 + 64 + 20)
    );
    assert_eq!(left.ids().chain(right.ids()).collect::<Vec<_>>(), expected);
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        for threads in [1, 4, 16] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let (tracked, other) = world
                        .borrow::<(View<'_, Tracked>, View<'_, Other>)>()
                        .unwrap();
                    let mut actual = (tracked.inserted() | other.modified())
                        .par_iter()
                        .with_id()
                        .map(|(id, _)| id)
                        .collect::<Vec<_>>();
                    let mut expected = expected.clone();
                    actual.sort_unstable();
                    expected.sort_unstable();
                    assert_eq!(actual, expected);
                });
        }
    }
    drop(tracked);
    drop(other);
    world.clear_all_inserted();
    let (tracked, other) = world
        .borrow::<(View<'_, Tracked>, View<'_, Other>)>()
        .unwrap();
    assert_eq!(
        (tracked.inserted() | other.modified())
            .iter()
            .ids()
            .collect::<Vec<_>>(),
        [ids[65], ids[640], ids[1299]]
    );
}

/// Asserts that chunk runs at the start, across a 64 chunks boundary, at a short final chunk,
/// and in two disjoint runs are retained as the rows of exactly these chunks.
#[test]
fn retained_chunk_runs() {
    use crate::sparse_set::tracking_plan::TrackingPlan;

    let len = 130 * 64 - 7;
    for runs in [
        [0..4, 0..0],
        [62..66, 0..0],
        [127..130, 0..0],
        [2..5, 63..67],
    ] {
        let selected: Vec<_> = (0..len)
            .filter(|index| runs.iter().any(|run| run.contains(&(index / 64))))
            .collect();
        let plan = TrackingPlan::build(len, |chunk| runs.iter().any(|run| run.contains(&chunk)));

        let rows: Vec<_> = plan.ranges().into_iter().flatten().collect();
        assert_eq!(rows, selected);
    }
}

/// Returns a world with `len` entities holding `Tracked(i)` and `A(i)`, where only the
/// components of `modified` rows are modified since the last clear.
pub(super) fn modified_rows(len: usize, modified: &[usize]) -> (World, Vec<EntityId>) {
    let mut world = World::new_for_test();
    let ids: Vec<_> = (0..len)
        .map(|i| world.add_entity((A(i as u32), Tracked(i))))
        .collect();
    world.clear_all_inserted_and_modified();
    world.run(|_: View<'_, Tracked>| {});

    let mut tracked = world.borrow::<ViewMut<'_, Tracked>>().unwrap();
    for &row in modified {
        (&mut tracked).get(ids[row]).unwrap().0 += 0;
    }
    drop(tracked);

    (world, ids)
}

/// Returns the segment start the only window of `row` installs.
fn window_start(row: &[NodeState]) -> usize {
    let [NodeState::Window { segment_start }] = row else {
        panic!("a tracking filter's rows hold a single window");
    };

    *segment_start
}

/// Asserts that a sparse captain's initial cursor walks its first retained range, starting at
/// a nonzero row, and that its single follow-up walks the second range up to the short final
/// chunk. No other row is walked.
#[test]
fn sparse_cursor() {
    let (world, ids) = modified_rows(323, &[70, 260, 321]);
    let tracked = world.borrow::<View<'_, Tracked>>().unwrap();

    let iter = tracked.modified().iter();
    assert_eq!(iter.shiperator.inner.0.segment_start, 64);
    assert_eq!(iter.cursor.len(), 64);
    // SAFE: The cursor isn't empty.
    assert_eq!(unsafe { iter.cursor.current() }, ids[64]);

    let schedule = iter.schedule.as_ref().unwrap();
    let follow_ups: Vec<_> = schedule.follow_ups().collect();
    assert_eq!(follow_ups.len(), 1);
    assert_eq!(window_start(schedule.plan().row(&follow_ups[0])), 256);
    assert_eq!(follow_ups[0].len(), 67);
    // SAFE: The segment isn't empty.
    assert_eq!(unsafe { follow_ups[0].cursor().current() }, ids[256]);
}

/// Asserts that a lone retained run, starting at row 64 and ending in the short final chunk,
/// becomes the initial cursor without any schedule, and yields exactly the modified rows
/// with their own components, alone and inside a tuple.
#[test]
fn lone_run_cursor() {
    let (world, ids) = modified_rows(259, &[70, 130, 200, 257]);
    let (a, tracked) = world.borrow::<(View<'_, A>, View<'_, Tracked>)>().unwrap();

    let iter = tracked.modified().iter();
    assert_eq!(iter.shiperator.inner.0.segment_start, 64);
    assert_eq!(iter.shiperator.retained_rows, 195);
    assert_eq!(iter.cursor.len(), 195);
    assert!(iter.schedule.is_none());

    let alone: Vec<_> = iter
        .with_id()
        .map(|(id, tracked)| (id, tracked.0))
        .collect();
    assert_eq!(
        alone,
        [
            (ids[70], 70),
            (ids[130], 130),
            (ids[200], 200),
            (ids[257], 257)
        ]
    );

    let iter = (&a, tracked.modified()).iter();
    assert!(iter.schedule.is_none());
    let tuple: Vec<_> = iter
        .with_id()
        .map(|(id, (a, tracked))| (id, a.0 as usize, tracked.0))
        .collect();
    assert_eq!(
        tuple,
        [
            (ids[70], 70, 70),
            (ids[130], 130, 130),
            (ids[200], 200, 200),
            (ids[257], 257, 257)
        ]
    );
}

/// Asserts that a run starting at row 192 reads row 192's id, timestamp and component first.
#[test]
fn run_start() {
    let (world, ids) = modified_rows(256, &[192]);
    let tracked = world.borrow::<View<'_, Tracked>>().unwrap();

    let mut iter = tracked.modified().iter().with_id();
    let (id, component) = iter.next().unwrap();

    assert_eq!(id, ids[192]);
    assert_eq!(component.0, 192);
    assert!(iter.next().is_none());
}

/// Asserts that each id is paired with its own component while the walk moves from the first
/// range to the follow-up, whether the tracking filter drives alone or inside a tuple.
#[test]
fn pairs_across_segments() {
    let (world, ids) = modified_rows(259, &[70, 127, 192, 257]);
    let (a, tracked) = world.borrow::<(View<'_, A>, View<'_, Tracked>)>().unwrap();

    let alone: Vec<_> = tracked
        .modified()
        .iter()
        .with_id()
        .map(|(id, tracked)| (id, tracked.0))
        .collect();
    assert_eq!(
        alone,
        [
            (ids[70], 70),
            (ids[127], 127),
            (ids[192], 192),
            (ids[257], 257)
        ]
    );

    let iter = (&a, tracked.modified()).iter();
    assert_eq!(iter.shiperator.single_captain, 1);
    let tuple: Vec<_> = iter
        .with_id()
        .map(|(id, (a, tracked))| (id, a.0 as usize, tracked.0))
        .collect();
    assert_eq!(
        tuple,
        [
            (ids[70], 70, 70),
            (ids[127], 127, 127),
            (ids[192], 192, 192),
            (ids[257], 257, 257)
        ]
    );
}

/// Asserts that an `Or` whose first branch retains nothing starts with its second branch's
/// first range and still enters that branch's follow-up.
#[test]
fn empty_first_or_branch() {
    let (world, ids) = modified_rows(259, &[70, 257]);
    let (a, tracked) = world.borrow::<(View<'_, A>, View<'_, Tracked>)>().unwrap();

    let iter = (tracked.inserted() | tracked.modified()).iter();
    assert_eq!(iter.shiperator.branch, OrBranch::B);
    assert_eq!(iter.cursor.len(), 64);
    assert_eq!(iter.ids().collect::<Vec<_>>(), [ids[70], ids[257]]);

    let tuple = (&a, tracked.inserted() | tracked.modified()).iter();
    assert_eq!(tuple.ids().collect::<Vec<_>>(), [ids[70], ids[257]]);
}

/// Asserts that an entity both branches of an `Or` retain is only yielded by the first branch,
/// and that rows only the second branch retains still come after.
#[test]
fn overlapping_or_branches() {
    let mut world = World::new_for_test();
    let ids: Vec<_> = (0..259)
        .map(|i| world.add_entity((Tracked(i), Other)))
        .collect();
    world.clear_all_inserted_and_modified();
    world.run(|_: View<'_, Tracked>| {});
    {
        let (mut tracked, mut other) = world
            .borrow::<(ViewMut<'_, Tracked>, ViewMut<'_, Other>)>()
            .unwrap();
        for row in [70, 200] {
            (&mut tracked).get(ids[row]).unwrap().0 += 0;
        }
        for row in [70, 130, 258] {
            *(&mut other).get(ids[row]).unwrap() = Other;
        }
    }
    let (tracked, other) = world
        .borrow::<(View<'_, Tracked>, View<'_, Other>)>()
        .unwrap();

    let yielded: Vec<_> = crate::or::Or((tracked.modified(), other.modified()))
        .iter()
        .with_id()
        .map(|(id, item)| (id, matches!(item, OneOfTwo::One(_))))
        .collect();

    assert_eq!(
        yielded,
        [
            (ids[70], true),
            (ids[200], true),
            (ids[130], false),
            (ids[258], false)
        ]
    );
}

/// Asserts that a forced driver walking entities in reverse looks each one up in a sparse
/// tracking filter and gets that entity's own component.
#[test]
fn forced_reverse_slice() {
    let (world, ids) = modified_rows(259, &[70, 200, 257]);
    let tracked = world.borrow::<View<'_, Tracked>>().unwrap();
    let reversed: Vec<_> = ids.iter().rev().copied().collect();

    let iter = (&reversed[..], tracked.modified()).iter();
    assert_eq!(iter.shiperator.single_captain, 0);
    let pairs: Vec<_> = iter.map(|(id, tracked)| (id, tracked.0)).collect();

    assert_eq!(pairs, [(ids[257], 257), (ids[200], 200), (ids[70], 70)]);
}

/// Asserts that mutable items of a sparse tracking captain, across its first range and its
/// follow-up, write their own components, and leave every other row untouched.
#[test]
fn mutable_results() {
    let (world, ids) = modified_rows(259, &[70, 200, 257]);
    let mut tracked = world.borrow::<ViewMut<'_, Tracked>>().unwrap();

    let written: Vec<_> = tracked
        .modified_mut()
        .iter()
        .with_id()
        .map(|(id, mut tracked)| {
            tracked.0 += 1000;
            id
        })
        .collect();
    assert_eq!(written, [ids[70], ids[200], ids[257]]);

    for (row, &id) in ids.iter().enumerate() {
        let expected = if [70, 200, 257].contains(&row) {
            row + 1000
        } else {
            row
        };
        assert_eq!(tracked[id].0, expected);
    }
}

/// Asserts that repeated `next` and `fold` yield the same ids and components for a sparse
/// tracking captain, alone and inside a tuple, after `next` consumed part of the first range.
#[test]
fn next_matches_fold() {
    let (world, _) = modified_rows(259, &[70, 127, 192, 257]);
    let (a, tracked) = world.borrow::<(View<'_, A>, View<'_, Tracked>)>().unwrap();

    // `for` drives the iterator with repeated `next` calls.
    let mut by_next = Vec::new();
    for (id, tracked) in tracked.modified().iter().with_id() {
        by_next.push((id, tracked.0));
    }
    let by_fold =
        tracked
            .modified()
            .iter()
            .with_id()
            .fold(Vec::new(), |mut pairs, (id, tracked)| {
                pairs.push((id, tracked.0));
                pairs
            });
    assert_eq!(by_next, by_fold);

    let mut iter = (&a, tracked.modified()).iter().with_id();
    let first = iter.next().unwrap();
    let rest = iter.fold(Vec::new(), |mut ids, (id, _)| {
        ids.push(id);
        ids
    });
    let mut by_next = Vec::new();
    for (id, _) in (&a, tracked.modified()).iter().with_id() {
        by_next.push(id);
    }
    assert_eq!(by_next[0], first.0);
    assert_eq!(by_next[1..], rest);
}
