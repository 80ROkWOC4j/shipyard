//! Benchmarks for tracking storages: chunk summaries, planning and the iterators built from them.
//!
//! - `captain`: which tracking storage supplies the entity IDs, flat and nested tuples.
//! - `chunks`: iteration over tracked storages with and without recent changes, and the cost of
//!   maintaining the chunk summaries when writing and inserting.
//! - `metadata`: the cost of marking modifications, single-threaded and in parallel.
//! - `mixed`: tracked storages next to ordinary ones, read and write consumers.
//! - `plan`: the retained chunk ranges, see `tracking/plan.rs`.
//!
//! - `cargo bench --bench tracking` runs every case, a filter after `--` picks cases by id.
//! - `-- --save-baseline <name>` on one build then `-- --baseline <name>` on another compares
//!   the two.

#[path = "tracking/captain.rs"]
mod captain;
#[path = "tracking/chunks.rs"]
mod chunks;
#[path = "tracking/metadata.rs"]
mod metadata;
#[path = "tracking/mixed.rs"]
mod mixed;
#[path = "tracking/plan.rs"]
mod plan;

use criterion::{Criterion, criterion_group, criterion_main};
use std::time::Duration;

fn benchmarks(criterion: &mut Criterion) {
    captain::flat(criterion);
    captain::nested(criterion);
    chunks::bench(criterion);
    metadata::bench(criterion);
    mixed::bench(criterion);
    plan::planning(criterion);
    plan::half_eligible(criterion);
    plan::construction(criterion);
    plan::runs(criterion);
}

criterion_group! {
    name = tracking;
    config = Criterion::default().sample_size(20)
        .warm_up_time(Duration::from_millis(200))
        .measurement_time(Duration::from_secs(1))
        .without_plots();
    targets = benchmarks
}
criterion_main!(tracking);
