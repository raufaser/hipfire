// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the hipfire authors
//
// C2 oracle (Phase 2 of the prefill-lever queue, UNMEASURED): the fused
// one-row dense projections (`Gpu::inkling2_fz_gemv_segs`) compiled for exact
// gfx1100 against the 5-launch split chain (`weight_gemv_prerotated`) at the
// served shapes (k = 2304; m = 3072/1024/1024/384/3072 for Q/K/V/Rel/gate).
//
// Pass = 128/128 probes bit-exact across all five projections. Any failure
// kills the C2 lever: the launch count is a deliberate correctness tax, do
// not reshape the arithmetic to pass. The G0 inventory around the fused arm
// names the bound segs symbol, so the receipt says which kernel the oracle
// covered.
//
// ```sh
// INKLING2_SEGS_ORACLE=1 HIPFIRE_GRAPH=0 \
//   cargo test --release -p hipfire-arch-inkling2 --test segs_gfx1100_oracle_hw -- \
//   --ignored --nocapture --test-threads=1
//! ```

use hipfire_runtime::llama::{weight_gemv_prerotated, WeightTensor};
use rdna_compute::inkling2_fuse_row::FzGemvSeg;
use rdna_compute::{DType, Gpu, GpuTensor};

/// Served dense-projection shapes: (name, m) at k = 2304.
const PROJS: [(&str, usize); 5] = [
    ("q", 3072),
    ("k", 1024),
    ("v", 1024),
    ("rel", 384),
    ("gate", 3072),
];
const K: usize = 2304;
const PROBES: usize = 128;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn f32n(&mut self) -> f32 {
        // Uniform in [-2, 2): finite outputs guaranteed
        // (|u| <= 15, |x| <= 2, K = 2304 -> |sum| <= 69120).
        ((self.next() >> 33) as f64 / (1u64 << 31) as f64 * 4.0 - 2.0) as f32
    }
    fn byte(&mut self) -> u8 {
        (self.next() >> 33) as u8
    }
}

fn upload(gpu: &mut Gpu, bytes: &[u8]) -> GpuTensor {
    gpu.upload_raw(bytes, &[bytes.len()]).expect("upload")
}

/// One synthetic MQ4G256V2 weight tensor (m rows x k cols, 136 B groups).
/// Headers carry d = 1.0, z = 0.0 per half (finite by construction); codes
/// are random nibbles. Bitwise-equality needs well-formed finite inputs,
/// not model weights.
fn synth_mq4(gpu: &mut Gpu, rng: &mut Rng, m: usize) -> (WeightTensor, Vec<u8>) {
    let groups = m * (K / 256);
    let mut bytes = vec![0u8; groups * 136];
    for g in 0..groups {
        let o = g * 136;
        // d0 = 1.0f16, z0 = 0, d1 = 1.0f16, z1 = 0 (LE).
        bytes[o..o + 8].copy_from_slice(&[0x00, 0x3C, 0x00, 0x00, 0x00, 0x3C, 0x00, 0x00]);
        for b in bytes[o + 8..o + 136].iter_mut() {
            *b = rng.byte();
        }
    }
    // AWQ per-channel scales: K f16 ones (the admission flag; the fused and
    // split kernels both read the per-group header scales).
    let mut awq = vec![0u8; K * 2];
    for c in awq.chunks_exact_mut(2) {
        c.copy_from_slice(&[0x00, 0x3C]);
    }
    let buf = upload(gpu, &bytes);
    let awq_scale = upload(gpu, &awq);
    (
        WeightTensor {
            buf,
            gpu_dtype: DType::MQ4G256V2,
            m,
            k: K,
            row_stride: 0,
            awq_scale: Some(awq_scale),
            lloyd_lut_e4m3: None,
            lloyd_lut_f16: None,
            lloyd_lut_c16: None,
        },
        bytes,
    )
}

#[test]
#[ignore = "needs a gfx1100 card"]
fn fused_segs_match_the_split_chain_on_gfx1100() {
    let mut gpu = Gpu::init().expect("gpu");
    assert_eq!(
        gpu.arch.as_str(),
        "gfx1100",
        "the C2 oracle is gfx1100-only: the segs exclusion under test is gfx1100's"
    );
    let mut rng = Rng(0x5E65_5F55_5E11_0001);
    let mut x = vec![0f32; K];
    for v in x.iter_mut() {
        *v = rng.f32n();
    }
    let x_rot = gpu.upload_f32(&x, &[K]).expect("x_rot");

    for probe in 0..PROBES {
        // Fresh weights per probe (headers stay d = 1.0 / z = 0.0; codes vary).
        let mut ws = Vec::new();
        let mut wbytes = Vec::new();
        for (_, m) in &PROJS {
            let (w, b) = synth_mq4(&mut gpu, &mut rng, *m);
            ws.push(w);
            wbytes.push(b);
        }
        // Arm A: the 5-launch split chain.
        let mut split = Vec::new();
        for (w, (_, m)) in ws.iter().zip(PROJS.iter()) {
            let y = gpu.zeros(&[*m], DType::F32).expect("y");
            weight_gemv_prerotated(&mut gpu, w, &x_rot, Some(&x_rot), &y).expect("split gemv");
            split.push(gpu.download_f32(&y).expect("dl split"));
        }
        // Arm B: the fused segs, under G0 inventory (names the bound symbol).
        let ys: Vec<GpuTensor> = PROJS
            .iter()
            .map(|(_, m)| gpu.zeros(&[*m], DType::F32).expect("y"))
            .collect();
        let segs: Vec<FzGemvSeg<'_>> = ws
            .iter()
            .zip(ys.iter())
            .map(|(w, y)| FzGemvSeg {
                w: &w.buf,
                x_rot: &x_rot,
                y,
                m: w.m,
            })
            .collect();
        gpu.replay.begin_g0_observation().expect("g0 begin");
        gpu.inkling2_fz_gemv_segs(&segs, K).expect("fused segs");
        let seen = gpu.replay.finish_g0_observation().expect("g0 finish");
        assert_eq!(seen.len(), 1, "one fused launch per step");
        if probe == 0 {
            eprintln!("[segs-oracle] bound symbol: {}", seen[0].kernel);
        }
        for (i, ((name, m), y)) in PROJS.iter().zip(ys.iter()).enumerate() {
            let got = gpu.download_f32(y).expect("dl fused");
            assert_eq!(got.len(), *m, "proj {name} len");
            for (j, (a, b)) in split[i].iter().zip(got.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "probe {probe} proj {name} lane {j}: split {:08x} != fused {:08x} \
                     (k={K} m={m}; failing case recorded, lever dead — do not reshape)",
                    a.to_bits(),
                    b.to_bits()
                );
            }
        }
    }
    eprintln!("[segs-oracle] PASS 128/128 exact across all five projections");
}
