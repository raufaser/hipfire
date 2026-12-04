// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the hipfire authors
//
// C1 ABBA (Phase 1 of the prefill-lever queue, MEASURED): stock eager decode
// vs the frozen eager arm behind `HIPFIRE_INK_FROZEN_EAGER=1`, one served
// decode step at a time on mq4-base (max-seq 8192) through the real serve
// path (`forward_plain_ar_gpu` → `DecodeServe::step` → `eager_step`).
//
// One arm per invocation (`INK_ABBA_ARM=stock|frozen`), interleaved by the
// driver as ABBA per round with fresh processes (fresh loads). Per
// invocation: load, prefill 5302 LCG tokens (md5 printed), 4 throwaway
// steps, 32 timed steps (per-step ms printed), then a G0 inventoried step
// (launch count) plus funnel counters (alloc counts). The arm is verified
// by mechanism, not by log text: the frozen arm must show 0 arena allocs
// and 0 RowMaps uploads, the stock arm ~1570 allocs + 1 upload.
//
// Kill rule: ABBA median CI contains 0 → kill C1 (keep the funnel);
// CI excludes 0 → promote (default-on + KLD re-pin as follow-on).
//
// ```sh
// INK_ABBA_ARM=stock INKLING2_MQ4=.../inkling2-mini-mq4-base.hfq HIPFIRE_GRAPH=0 \
//   frozen_abba_hw --ignored --nocapture --test-threads=1 abba_step
//! ```

use hipfire_arch_inkling2::arch_model::{Inkling2Bundle, Inkling2State};
use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::decode_serve::forward_plain_ar_gpu;
use hipfire_arch_inkling2::funnel;
use hipfire_arch_inkling2::gpu::upload;
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_arch_inkling2::{forward_prefill_gpu, PrefillLogits};
use hipfire_runtime::hfq::HfqFile;
use rdna_compute::Gpu;
use sha2::{Digest, Sha256};
use std::time::Instant;

/// Decode-step shape under test: 5302 prefilled rows, timed steps from 5302.
const PREFILL_ROWS: usize = 5302;
const MAX_SEQ: usize = 8192;
const THROWAY: usize = 4;
const STEPS: usize = 32;

fn tokens(n: usize) -> Vec<u32> {
    let mut s = 0x1234_5678_9ABC_def0u64;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) % 199_000) as u32 + 100
        })
        .collect()
}

fn md5hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[test]
#[ignore = "needs the mq4-base artifact on a gfx1100 / gfx1201 / gfx1151 card"]
fn abba_step() {
    let arm = std::env::var("INK_ABBA_ARM").expect("set INK_ABBA_ARM=stock|frozen");
    assert!(
        arm == "stock" || arm == "frozen",
        "INK_ABBA_ARM must be stock|frozen, got {arm}"
    );
    if arm == "frozen" {
        assert_ne!(
            std::env::var("HIPFIRE_INK_FROZEN_EAGER").as_deref(),
            Ok("0"),
            "the frozen arm needs HIPFIRE_INK_FROZEN_EAGER=1 or unset (product default on gfx1100)"
        );
    } else {
        assert_eq!(
            std::env::var("HIPFIRE_INK_FROZEN_EAGER").as_deref(),
            Ok("0"),
            "the stock arm needs HIPFIRE_INK_FROZEN_EAGER=0 (frozen is product-default on gfx1100)"
        );
    }
    let mut gpu = Gpu::init().expect("gpu");
    eprintln!("[abba] arch={} arm={arm} max_seq={MAX_SEQ}", gpu.arch);
    let art = std::env::var("INKLING2_MQ4").expect("set INKLING2_MQ4 to the mq4-base .hfq");
    let hfq = HfqFile::open(std::path::Path::new(&art)).expect("open artifact");
    let cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("config");
    let weights = Inkling2Weights::load(&hfq, &cfg).expect("weights");
    let (gw, mut gs) = upload(
        &weights,
        &cfg,
        &mut gpu,
        MAX_SEQ,
        hipfire_arch_inkling2::Inkling2KvCodec::F16,
    )
    .expect("upload");
    let mut b = Inkling2Bundle {
        config: cfg,
        weights,
        state: Inkling2State { seq_pos: 0 },
        eos_tok: 200006,
        gpu_weights: Some(gw),
        gpu_state: Some(gs),
    };
    let toks = tokens(PREFILL_ROWS);
    let mut tb = Vec::with_capacity(toks.len() * 4);
    for t in &toks {
        tb.extend_from_slice(&t.to_le_bytes());
    }
    eprintln!("[abba] prompt_tokens={PREFILL_ROWS} prompt_sha256={}", md5hex(&tb));
    if !toks.is_empty() {
        forward_prefill_gpu(&mut b, &mut gpu, &toks, 0, PrefillLogits::None).expect("prefill");
    }
    gpu.hip.device_synchronize().expect("drain prefill");
    let mut logits = Vec::new();
    // Throwaway steps (module/scratch warmup, first-step effects).
    for i in 0..THROWAY {
        forward_plain_ar_gpu(&mut b, &mut gpu, toks[i % toks.len()], PREFILL_ROWS + i, &mut logits)
            .expect("warmup step");
    }
    // Optional logits dump for cross-arm bitwise parity
    // (`INK_ABBA_DUMP=path`: raw LE f32 of every timed step, positions and
    // tokens identical across arms by construction).
    let dump = std::env::var("INK_ABBA_DUMP").ok();
    let mut dump_bytes = Vec::new();
    // Timed steps.
    let mut step_us = Vec::with_capacity(STEPS);
    for i in 0..STEPS {
        let t = Instant::now();
        forward_plain_ar_gpu(
            &mut b,
            &mut gpu,
            toks[(THROWAY + i) % toks.len()],
            PREFILL_ROWS + THROWAY + i,
            &mut logits,
        )
        .expect("timed step");
        step_us.push(t.elapsed().as_secs_f64() * 1e6);
        if dump.is_some() {
            for v in &logits {
                dump_bytes.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
    }
    if let Some(path) = dump {
        std::fs::write(&path, &dump_bytes).expect("dump logits");
        eprintln!(
            "[abba] arm={arm} dumped {} steps x {} logits ({} bytes) to {path}",
            STEPS,
            logits.len(),
            dump_bytes.len()
        );
    }
    let mut srt = step_us.clone();
    srt.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = srt[srt.len() / 2];
    eprintln!(
        "[abba] arm={arm} steps={STEPS} median_step_us={median:.1} tok_s={:.2}",
        1e6 / median
    );
    for (i, us) in step_us.iter().enumerate() {
        eprintln!("[abba] arm={arm} step[{i}] {us:.1} us");
    }
    // Mechanism check: one more step under G0 + funnel counters.
    funnel::reset();
    gpu.replay.begin_g0_observation().expect("g0 begin");
    forward_plain_ar_gpu(
        &mut b,
        &mut gpu,
        toks[0],
        PREFILL_ROWS + THROWAY + STEPS,
        &mut logits,
    )
    .expect("inventory step");
    let seen = gpu.replay.finish_g0_observation().expect("g0 finish");
    let (allocs, frees, rup, rfree) = funnel::counts();
    eprintln!(
        "[abba] arm={arm} launches={} arena_allocs={allocs} arena_frees={frees} rowmaps_up={rup} rowmaps_free={rfree}",
        seen.len()
    );
    if arm == "frozen" {
        assert_eq!(allocs, 0, "frozen arm must allocate nothing (0-alloc census)");
        assert_eq!(rup, 0, "frozen arm must not upload RowMaps");
        assert_eq!(seen.len(), 1264, "frozen census");
    } else {
        assert!(
            allocs >= 1500,
            "stock arm must show the ~1570 allocs, got {allocs}"
        );
        assert_eq!(rup, 1, "stock arm uploads RowMaps once per step");
        assert_eq!(seen.len(), 1264, "stock served census");
    }
}
