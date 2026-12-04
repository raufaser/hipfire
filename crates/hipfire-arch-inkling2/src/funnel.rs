// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the hipfire authors
//
// Served-step device-timer funnel (Phase 0 of the prefill-lever queue).
//
// Env-gated (`HIPFIRE_INK_FUNNEL=1`): accumulates host-side nanoseconds for
// the costs a per-kernel GPU timer cannot see — the stock eager decode's
// real HIP alloc/free pairs (`Arena::alloc` / `Arena::free`) and the
// one-row `RowMaps` upload + free. Per-kernel GPU times come from the
// `kernel-timing` scope the `prefill_funnel_hw` test holds (no production
// seam), zipped with the G0 launch inventory by index; the whole-step wall
// and GPU-busy come from the harness's own event pair.
//
// Zero cost when off: every site is one cached `AtomicBool` load.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

static ON: AtomicBool = AtomicBool::new(false);
static READ: AtomicBool = AtomicBool::new(false);

static ARENA_ALLOC_NS: AtomicU64 = AtomicU64::new(0);
static ARENA_ALLOC_N: AtomicU64 = AtomicU64::new(0);
static ARENA_FREE_NS: AtomicU64 = AtomicU64::new(0);
static ARENA_FREE_N: AtomicU64 = AtomicU64::new(0);
static ROWMAPS_UP_NS: AtomicU64 = AtomicU64::new(0);
static ROWMAPS_UP_N: AtomicU64 = AtomicU64::new(0);
static ROWMAPS_FREE_NS: AtomicU64 = AtomicU64::new(0);
static ROWMAPS_FREE_N: AtomicU64 = AtomicU64::new(0);

/// Whether the funnel is armed. Reads the env once per process.
pub fn on() -> bool {
    if !READ.swap(true, Ordering::AcqRel) {
        let armed = std::env::var("HIPFIRE_INK_FUNNEL").as_deref() == Ok("1");
        ON.store(armed, Ordering::Release);
    }
    ON.load(Ordering::Acquire)
}

/// Time `f` and add its wall nanoseconds to `ns` (counting one op in `n`).
/// No-op wrapper (still runs `f`) when the funnel is off.
pub fn time_into<R>(ns: &AtomicU64, n: &AtomicU64, f: impl FnOnce() -> R) -> R {
    if !on() {
        return f();
    }
    let t = Instant::now();
    let r = f();
    ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    n.fetch_add(1, Ordering::Relaxed);
    r
}

/// Host time of one [`crate::gpu_prefill`] arena allocation.
pub fn arena_alloc<R>(f: impl FnOnce() -> R) -> R {
    time_into(&ARENA_ALLOC_NS, &ARENA_ALLOC_N, f)
}

/// Host time of one [`crate::gpu_prefill`] arena free (all owned slots).
pub fn arena_free<R>(f: impl FnOnce() -> R) -> R {
    time_into(&ARENA_FREE_NS, &ARENA_FREE_N, f)
}

/// Host time of one one-row `RowMaps` upload (the H2D side only).
pub fn rowmaps_up<R>(f: impl FnOnce() -> R) -> R {
    time_into(&ROWMAPS_UP_NS, &ROWMAPS_UP_N, f)
}

/// Host time of one one-row `RowMaps` free (includes any device sync the
/// free itself forces — reported separately from the upload for exactly
/// this reason).
pub fn rowmaps_free<R>(f: impl FnOnce() -> R) -> R {
    time_into(&ROWMAPS_FREE_NS, &ROWMAPS_FREE_N, f)
}

/// Zero every accumulator (a fresh step starts from a clean table).
pub fn reset() {
    for c in [
        &ARENA_ALLOC_NS,
        &ARENA_ALLOC_N,
        &ARENA_FREE_NS,
        &ARENA_FREE_N,
        &ROWMAPS_UP_NS,
        &ROWMAPS_UP_N,
        &ROWMAPS_FREE_NS,
        &ROWMAPS_FREE_N,
    ] {
        c.store(0, Ordering::Relaxed);
    }
}

fn load(c: &AtomicU64) -> u64 {
    c.load(Ordering::Relaxed)
}

/// Raw counters for in-test arm verification (no printing):
/// (arena allocs, arena frees, rowmaps uploads, rowmaps frees).
pub fn counts() -> (u64, u64, u64, u64) {
    (
        load(&ARENA_ALLOC_N),
        load(&ARENA_FREE_N),
        load(&ROWMAPS_UP_N),
        load(&ROWMAPS_FREE_N),
    )
}

/// One-line-per-row funnel table on stderr (µs). Call after the step.
pub fn report() {
    eprintln!(
        "[inkling2 funnel] arena alloc: {:>10.1} us / {:>5} ops ({:.2} us/op)",
        load(&ARENA_ALLOC_NS) as f64 / 1e3,
        load(&ARENA_ALLOC_N),
        if load(&ARENA_ALLOC_N) == 0 {
            0.0
        } else {
            load(&ARENA_ALLOC_NS) as f64 / 1e3 / load(&ARENA_ALLOC_N) as f64
        }
    );
    eprintln!(
        "[inkling2 funnel] arena free : {:>10.1} us / {:>5} ops ({:.2} us/op)",
        load(&ARENA_FREE_NS) as f64 / 1e3,
        load(&ARENA_FREE_N),
        if load(&ARENA_FREE_N) == 0 {
            0.0
        } else {
            load(&ARENA_FREE_NS) as f64 / 1e3 / load(&ARENA_FREE_N) as f64
        }
    );
    eprintln!(
        "[inkling2 funnel] rowmaps up   : {:>10.1} us / {:>5} ops",
        load(&ROWMAPS_UP_NS) as f64 / 1e3,
        load(&ROWMAPS_UP_N)
    );
    eprintln!(
        "[inkling2 funnel] rowmaps free : {:>10.1} us / {:>5} ops (includes any free-forced device sync)",
        load(&ROWMAPS_FREE_NS) as f64 / 1e3,
        load(&ROWMAPS_FREE_N)
    );
}
