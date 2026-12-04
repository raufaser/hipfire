// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the hipfire authors
//
// Served-step device-timer funnel (Phase 0 of the prefill-lever queue).
//
// One served decode step at the 5302-token shape (5302 prefilled rows, the
// timed step at pos 5302) on the stable mq4-base reference. Prints the
// seven-row funnel table: whole-step wall, GPU-busy vs host gap, and
// per-group GPU times from the `kernel-timing` scope zipped with the G0
// launch inventory by index (both observe the same deterministic launch
// sequence at the same pos via separate reset+prefill cycles).
//
// Fallback (brief kill rule): if the timing scope's launch count differs
// from the G0 inventory (a launch bypassed the timed wrappers), the table
// reports device-vs-host split only, with per-symbol counts and unmapped
// per-launch times, and says so.
//
// ```sh
// INKLING2_MQ4=.../inkling2-mini-mq4-base.hfq HIPFIRE_GRAPH=0 HIPFIRE_INK_FUNNEL=1 \
//   cargo test --release -p hipfire-arch-inkling2 --test prefill_funnel_hw -- \
//   --ignored --nocapture --test-threads=1
//! ```

use hipfire_arch_inkling2::arch_model::{Inkling2Bundle, Inkling2State};
use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::funnel;
use hipfire_arch_inkling2::gpu::upload;
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_arch_inkling2::{forward_decode_gpu, forward_prefill_gpu, PrefillLogits};
use hipfire_runtime::hfq::HfqFile;
use rdna_compute::Gpu;
use std::collections::BTreeMap;
use std::time::Instant;

/// Decode-step shape under test: 5302 prefilled rows, timed step at 5302.
const PREFILL_ROWS: usize = 5302;
const MAX_SEQ: usize = 8192;
const RUNS: usize = 3;

fn tokens(n: usize) -> Vec<u32> {
    // Deterministic ids inside the vocabulary (LCG); content is irrelevant to timing.
    let mut s = 0x1234_5678_9abc_def0u64;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) % 199_000) as u32 + 100
        })
        .collect()
}

fn load(gpu: &mut Gpu) -> Inkling2Bundle {
    assert_eq!(
        std::env::var("HIPFIRE_GRAPH").as_deref(),
        Ok("0"),
        "the funnel requires HIPFIRE_GRAPH=0"
    );
    let art = std::env::var("INKLING2_MQ4").expect("set INKLING2_MQ4 to the mq4-base .hfq");
    let hfq = HfqFile::open(std::path::Path::new(&art)).expect("open artifact");
    let cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("config");
    let weights = Inkling2Weights::load(&hfq, &cfg).expect("weights");
    let (gw, gs) = upload(
        &weights,
        &cfg,
        gpu,
        MAX_SEQ,
        hipfire_arch_inkling2::Inkling2KvCodec::F16,
    )
    .expect("upload");
    Inkling2Bundle {
        config: cfg,
        weights,
        state: Inkling2State { seq_pos: 0 },
        eos_tok: 200006,
        gpu_weights: Some(gw),
        gpu_state: Some(gs),
    }
}

fn reset(b: &mut Inkling2Bundle, gpu: &mut Gpu) {
    b.state.seq_pos = 0;
    b.gpu_state
        .as_mut()
        .unwrap()
        .reset_session_state(gpu)
        .expect("reset");
}

fn prefill(b: &mut Inkling2Bundle, gpu: &mut Gpu, toks: &[u32]) {
    forward_prefill_gpu(b, gpu, toks, 0, PrefillLogits::None).expect("prefill");
}

/// Best-effort group map from kernel symbol substring to funnel row.
/// Unmatched symbols fall into `other` and are printed verbatim so the first
/// GPU run calibrates this map against the real inventory.
fn group_of(kernel: &str) -> &'static str {
    let k = kernel;
    // (c) the 5 dense GEMVs: one-row projection chain + wgate/wo linears.
    if k.contains("gemv") && !k.contains("moe") && !k.contains("expert") {
        return "dense-gemv";
    }
    if k.contains("mix_norm_rot") || k.contains("gate_rot") && !k.contains("fz_gate_rot") {
        return "dense-producer";
    }
    // (b) C3: the two tiny per-visit launches.
    if k.contains("fz_gate_rot") || k.contains("fz_conv_res") {
        return "c3";
    }
    // (d) the 96 expert twins: grouped gate_up + down.
    if k.contains("moe_grouped") || k.contains("expert") {
        return "experts";
    }
    // (e) the LM head.
    if k.contains("unembed") || k.contains("lm_head") || k.contains("logit") {
        return "head";
    }
    // (f) FA2 partial + merge.
    if k.contains("fa2") || k.contains("attn") {
        return "attn-fa2";
    }
    // (g) copies (RowMaps/H2D/D2H) never appear in the kernel-timing scope;
    // they surface here only if a copy kernel exists.
    if k.contains("copy") || k.contains("memcpy") || k.contains("upload") {
        return "copies";
    }
    "other"
}

#[test]
#[ignore = "needs the mq4-base artifact on a gfx1100 / gfx1201 / gfx1151 card"]
fn served_step_funnel() {
    std::env::set_var("HIPFIRE_INK_FUNNEL", "1");
    let mut gpu = Gpu::init().expect("gpu");
    eprintln!("[funnel] arch={} max_seq={MAX_SEQ}", gpu.arch);
    // The strict per-kernel timing pool lives outside every measured window.
    // Sized just over one ~1264-launch decode step: a giant pool makes
    // hipEventElapsedTime report invalid durations on this driver (WDDM event
    // pressure; the failing pairs are stochastic across runs, not kernel
    // specific, so the fix is sizing, not clamping).
    gpu.lab_prepare_kernel_timing(1536)
        .expect("prepare kernel timing");
    let toks = tokens(PREFILL_ROWS);

    // ONE load for the whole test: weights/KV/scratch persist across runs
    // (a second load would pin a second copy of the 13.6 GB weights — the
    // slab views are only released by an explicit unload, not by drop).
    let mut b = load(&mut gpu);

    let mut walls_us: Vec<f64> = Vec::new();
    let mut gpu_busy_us: Vec<f64> = Vec::new();
    let mut launch_counts: Vec<usize> = Vec::new();

    for run in 0..RUNS {
        // Cycle A: G0 inventory of the step at pos PREFILL_ROWS.
        reset(&mut b, &mut gpu);
        prefill(&mut b, &mut gpu, &toks);
        // Drain the prefill before the measured region everywhere (cycle A
        // for sequence identity with cycle B): without this, the first
        // sync point inside the step absorbs the whole prefill tail and the
        // wall misattributes ~300 ms of prefill drain to one decode step.
        gpu.hip.device_synchronize().expect("drain prefill");
        gpu.replay.begin_g0_observation().expect("g0 begin");
        let _ = forward_decode_gpu(&mut b, &mut gpu, toks[0], PREFILL_ROWS).expect("g0 step");
        let seen = gpu
            .replay
            .finish_g0_observation()
            .expect("g0 finish")
            .iter()
            .map(|l| (l.kernel.clone(), l.grid, l.block))
            .collect::<Vec<_>>();

        // Cycle B: the identical step under the timing scope (same bundle,
        // freshly reset + prefilled so the launch sequence is identical).
        reset(&mut b, &mut gpu);
        prefill(&mut b, &mut gpu, &toks);
        gpu.hip.device_synchronize().expect("drain prefill");
        funnel::reset();
        let e0 = gpu
            .hip
            .event_create_with_flags(0)
            .expect("timing event");
        let e1 = gpu
            .hip
            .event_create_with_flags(0)
            .expect("timing event");
        gpu.hip.event_record(&e0, None).expect("record start");
        let wall = Instant::now();
        // Scope-overhead control (`HIPFIRE_INK_FUNNEL_SCOPE=0`): the same
        // step bracketed by the harness event pair only, with no per-kernel
        // timing scope. Compares the scope's own cost against the bare step.
        let scope = std::env::var("HIPFIRE_INK_FUNNEL_SCOPE").as_deref() != Ok("0");
        if scope {
            gpu.lab_begin_kernel_timing().expect("timing begin");
        }
        let _ = forward_decode_gpu(&mut b, &mut gpu, toks[0], PREFILL_ROWS).expect("timed step");
        let wall_us = wall.elapsed().as_secs_f64() * 1e6;
        gpu.hip.event_record(&e1, None).expect("record stop");
        gpu.hip.event_synchronize(&e1).expect("sync stop");
        let busy_us = gpu.hip.event_elapsed_ms(&e0, &e1).expect("elapsed") as f64 * 1e3;
        gpu.hip.event_destroy(e0).expect("destroy");
        gpu.hip.event_destroy(e1).expect("destroy");
        funnel::report();

        if !scope {
            eprintln!(
                "[funnel] run {run} NO-SCOPE: wall {wall_us:.1} us, gpu-busy {busy_us:.1} us, host-gap {:.1} us, g0 launches {}",
                wall_us - busy_us,
                seen.len()
            );
            walls_us.push(wall_us);
            gpu_busy_us.push(busy_us);
            launch_counts.push(seen.len());
            continue;
        }
        let report = gpu.lab_finish_kernel_timing().expect("timing finish");

        eprintln!(
            "[funnel] run {run}: wall {wall_us:.1} us, gpu-busy {busy_us:.1} us, host-gap {:.1} us, g0 launches {}, timed launches {}",
            wall_us - busy_us,
            seen.len(),
            report.per_kernel_ms.len()
        );
        walls_us.push(wall_us);
        gpu_busy_us.push(busy_us);
        launch_counts.push(seen.len());

        // Per-symbol table (count x total GPU ms), groups best-effort.
        if report.per_kernel_ms.len() == seen.len() {
            let mut groups: BTreeMap<&str, (usize, f64)> = BTreeMap::new();
            let mut sym: BTreeMap<&str, (usize, f64)> = BTreeMap::new();
            for ((name, _, _), ms) in seen.iter().zip(report.per_kernel_ms.iter()) {
                let e = groups.entry(group_of(name)).or_insert((0, 0.0));
                e.0 += 1;
                e.1 += *ms as f64 * 1e3;
                let e = sym.entry(name.as_str()).or_insert((0, 0.0));
                e.0 += 1;
                e.1 += *ms as f64 * 1e3;
            }
            eprintln!("[funnel] run {run} per-group GPU us:");
            for (g, (n, us)) in &groups {
                eprintln!("    {g:>15}: {n:>5} launches {us:>10.1} us");
            }
            eprintln!("[funnel] run {run} all-symbols by GPU us:");
            let mut v: Vec<(&str, (usize, f64))> =
                sym.into_iter().map(|(k, v)| (k, v)).collect();
            v.sort_by(|a, b| b.1 .1.partial_cmp(&a.1 .1).unwrap());
            for (name, (n, us)) in v.iter() {
                eprintln!("    {n:>5} x {us:>10.1} us  {name}");
            }
            // Launch order at the seams: first/last 8 with grids (pins the
            // +1 non-visit launches: embed head, unembed, softcap).
            let timed = &report.per_kernel_ms;
            for (i, (name, grid, block)) in seen.iter().enumerate().take(8) {
                eprintln!(
                    "    head[{i}]: {:>10.1} us grid{grid:?} block{block:?} {name}",
                    timed[i] as f64 * 1e3
                );
            }
            for (k, i) in (seen.len().saturating_sub(8)..seen.len()).enumerate() {
                let (name, grid, block) = &seen[i];
                eprintln!(
                    "    tail[{k}]: {:>10.1} us grid{grid:?} block{block:?} {name}",
                    timed[i] as f64 * 1e3
                );
            }
        } else {
            eprintln!(
                "[funnel] run {run}: TIMING/INVENTORY MISMATCH ({} timed vs {} g0) — \
                 device-vs-host split only; per-symbol counts:",
                report.per_kernel_ms.len(),
                seen.len()
            );
            let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
            for (name, _, _) in &seen {
                *counts.entry(name.as_str()).or_default() += 1;
            }
            for (name, n) in &counts {
                eprintln!("    {n:>5} x {name}");
            }
            let total_timed_us: f64 =
                report.per_kernel_ms.iter().map(|ms| *ms as f64 * 1e3).sum();
            eprintln!(
                "[funnel] run {run}: timed GPU total {total_timed_us:.1} us (unmapped, {} launches)",
                report.per_kernel_ms.len()
            );
        }
    }

    gpu.lab_close_kernel_timing().expect("close timing");
    eprintln!(
        "[funnel] 3-run walls us: {walls_us:?} launches: {launch_counts:?} gpu-busy us: {gpu_busy_us:?}"
    );
    assert!(
        launch_counts.iter().all(|&n| n == launch_counts[0]),
        "launch inventory must be stable across runs"
    );
}
