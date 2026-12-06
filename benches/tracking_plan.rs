//! Same-sized inputs expose captain selection; batches run inside the Rayon pool.
use criterion::{Criterion, criterion_group, criterion_main};
use rayon::prelude::*;
use shipyard::{Component, Get, IntoIter, View, ViewMut, World, track};
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

struct Marker;
impl Component for Marker {
    type Tracking = track::Untracked;
}
struct Value(usize);
impl Component for Value {
    type Tracking = track::All;
}

fn consume(value: usize, work: bool) -> usize {
    if work {
        let mut hash = value as u64;
        for _ in 0..64 {
            hash ^= hash >> 7;
            hash = hash.wrapping_mul(0x9e3779b97f4a7c15);
        }
        black_box(hash);
    }
    black_box(value)
}

fn bench(c: &mut Criterion) {
    for threads in [1, 16] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let mut group = c.benchmark_group(format!("planning/{threads}"));
        for name in [
            "empty",
            "tail",
            "tail_work",
            "scattered",
            "fragmented",
            "dense",
            "small_driver",
            "unfiltered",
            "or_empty",
            "or_tail",
        ] {
            const N: usize = 65_536;
            let mut world = World::new();
            let ids: Vec<_> = (0..N).map(|i| world.add_entity((Value(i),))).collect();
            for &id in ids.iter().take(if name == "small_driver" { 64 } else { N }) {
                world.add_component(id, Marker);
            }
            world.clear_all_inserted_and_modified();
            // Start writes after the global clear's timestamp.
            world.run(|_: View<Value>| {});
            let mut expected = 0;
            {
                let mut values = world.borrow::<ViewMut<Value>>().unwrap();
                for (i, &id) in ids.iter().enumerate() {
                    let changed = match name {
                        "tail" | "tail_work" | "or_tail" => i >= N - 1024,
                        "scattered" => i % 64 == 0,
                        "fragmented" => i % 128 == 0,
                        "dense" | "unfiltered" => true,
                        _ => false,
                    };
                    if changed {
                        (&mut values).get(id).unwrap().0 = i;
                        expected += i;
                    }
                }
            }
            let run = |iterations| {
                pool.install(|| {
                    let (markers, values) = world.borrow::<(View<Marker>, View<Value>)>().unwrap();
                    let query = || {
                        if name.starts_with("or_") {
                            (values.inserted() | values.modified())
                                .par_iter()
                                .map(|v| match v {
                                    shipyard::iter::OneOfTwo::One(v)
                                    | shipyard::iter::OneOfTwo::Two(v) => consume(v.0, false),
                                })
                                .sum::<usize>()
                        } else if name == "unfiltered" {
                            (&markers, &values)
                                .par_iter()
                                .map(|(_, v)| consume(v.0, false))
                                .sum::<usize>()
                        } else {
                            (&markers, values.modified())
                                .par_iter()
                                .map(|(_, v)| consume(v.0, name == "tail_work"))
                                .sum::<usize>()
                        }
                    };
                    assert_eq!(query(), expected);
                    let start = Instant::now();
                    for _ in 0..iterations {
                        black_box(query());
                    }
                    start.elapsed()
                })
            };
            group.bench_function(name, |b| b.iter_custom(run));
        }
        group.finish();
    }
}

/// Rows per tracking chunk.
const CHUNK: usize = 64;
/// Both half-eligible layouts have 64 chunks of 64 rows, half of them modified.
const HALF_ROWS: usize = 4_096;

/// Same number of matching rows, different distribution: one run versus
/// alternating chunks.
const HALF_LAYOUTS: [(&str, fn(usize) -> bool); 2] = [
    ("half_prefix", |chunk| chunk < 32),
    ("half_alternating", |chunk| chunk % 2 == 0),
];

/// Single-storage `.modified()` with the same consumer on both layouts.
/// Times iterator construction through consumption, sequentially and in the
/// Rayon pools.
fn half_eligible(c: &mut Criterion) {
    for threads in [None, Some(1), Some(16)] {
        let pool = threads.map(|threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
        });
        let label = threads.map_or("seq".to_string(), |threads| threads.to_string());
        let mut group = c.benchmark_group(format!("half_eligible/{label}"));

        for (name, is_modified_chunk) in HALF_LAYOUTS {
            let mut world = World::new();
            let ids: Vec<_> = (0..HALF_ROWS)
                .map(|i| world.add_entity((Value(i),)))
                .collect();
            world.clear_all_inserted_and_modified();
            // Start writes after the global clear's timestamp.
            world.run(|_: View<Value>| {});

            // Per-ID `get` marks only the rows we touch. A full mutable
            // traversal would mark the whole storage and hide the plan.
            let mut expected = 0;
            let mut matching_rows = 0;
            {
                let mut values = world.borrow::<ViewMut<Value>>().unwrap();
                for (i, &id) in ids.iter().enumerate() {
                    if is_modified_chunk(i / CHUNK) {
                        (&mut values).get(id).unwrap().0 = i;
                        expected += i;
                        matching_rows += 1;
                    }
                }
            }
            assert_eq!(matching_rows, HALF_ROWS / 2);

            let values = world.borrow::<View<Value>>().unwrap();
            let query = || {
                if pool.is_some() {
                    values
                        .modified()
                        .par_iter()
                        .map(|v| consume(v.0, false))
                        .sum::<usize>()
                } else {
                    values
                        .modified()
                        .iter()
                        .map(|v| consume(v.0, false))
                        .sum::<usize>()
                }
            };
            let run = |iterations| {
                let timed = || {
                    assert_eq!(query(), expected);
                    let start = Instant::now();
                    for _ in 0..iterations {
                        black_box(query());
                    }
                    start.elapsed()
                };
                match &pool {
                    Some(pool) => pool.install(timed),
                    None => timed(),
                }
            };
            group.bench_function(name, |b| b.iter_custom(run));
        }
        group.finish();
    }
}

/// Chunks of 64 rows retained in each run layout, one exact match in each.
const RUN_CHUNKS: usize = 512;
/// Rows in the run layouts' storage, the same as `fragmented`'s.
const RUN_ROWS: usize = 65_536;
/// Run lengths in chunks: every run of retained chunks is followed by a gap of the same length.
/// 1 is the `fragmented` fixture (512 input runs, bridged into a single range), 2 is the
/// two-hot, two-cold layout (256 input runs, 256 ranges) and 512 is a single range.
const RUN_LENGTHS: [usize; 6] = [1, 2, 4, 16, 64, 512];

/// Builds the `fragmented` fixture with its retained chunks grouped in runs of `run_len`.
///
/// Storage length, number of retained chunks and number of exact matches don't depend on
/// `run_len`, only the number of runs does. Runs separated by a single skipped chunk are bridged
/// into one traversal range, runs separated by two or more skipped chunks stay separate.
fn run_world(run_len: usize) -> (World, usize) {
    let mut world = World::new();
    let ids: Vec<_> = (0..RUN_ROWS)
        .map(|i| world.add_entity((Value(i),)))
        .collect();
    for &id in &ids {
        world.add_component(id, Marker);
    }
    world.clear_all_inserted_and_modified();
    // Start writes after the global clear's timestamp.
    world.run(|_: View<Value>| {});

    let mut expected = 0;
    let mut matching_rows = 0;
    {
        let mut values = world.borrow::<ViewMut<Value>>().unwrap();
        for (i, &id) in ids.iter().enumerate() {
            let chunk = i / CHUNK;
            if i % CHUNK == 0 && (chunk / run_len) % 2 == 0 {
                (&mut values).get(id).unwrap().0 = i;
                expected += i;
                matching_rows += 1;
            }
        }
    }
    assert_eq!(matching_rows, RUN_CHUNKS);

    (world, expected)
}

/// Builds and drops the iterator without consuming it, for each run layout.
///
/// `tuple` is the `fragmented` query, `single` has no sailor so it never embeds the
/// tracking child's follow-ups in a second plan.
fn construction(c: &mut Criterion) {
    let mut group = c.benchmark_group("construction");
    for run_len in RUN_LENGTHS {
        let (world, _) = run_world(run_len);
        let (markers, values) = world.borrow::<(View<Marker>, View<Value>)>().unwrap();

        group.bench_function(format!("tuple/{}", RUN_CHUNKS / run_len), |b| {
            b.iter(|| drop(black_box((&markers, values.modified()).iter())))
        });
        group.bench_function(format!("single/{}", RUN_CHUNKS / run_len), |b| {
            b.iter(|| drop(black_box(values.modified().iter())))
        });
    }
    group.finish();
}

/// The `fragmented` query on each run layout, in the Rayon pools.
///
/// The name is the number of eligible runs in the input, not the number of traversal ranges.
fn runs(c: &mut Criterion) {
    for threads in [1, 16] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let mut group = c.benchmark_group(format!("runs/{threads}"));

        for run_len in RUN_LENGTHS {
            let (world, expected) = run_world(run_len);
            let run = |iterations| {
                pool.install(|| {
                    let (markers, values) = world.borrow::<(View<Marker>, View<Value>)>().unwrap();
                    let query = || {
                        (&markers, values.modified())
                            .par_iter()
                            .map(|(_, v)| consume(v.0, false))
                            .sum::<usize>()
                    };
                    assert_eq!(query(), expected);
                    let start = Instant::now();
                    for _ in 0..iterations {
                        black_box(query());
                    }
                    start.elapsed()
                })
            };
            group.bench_function(format!("{}", RUN_CHUNKS / run_len), |b| b.iter_custom(run));
        }
        group.finish();
    }
}

criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(20).warm_up_time(Duration::from_millis(200))
        .measurement_time(Duration::from_secs(1)).without_plots();
    targets = bench, half_eligible, construction, runs
}
criterion_main!(benches);
