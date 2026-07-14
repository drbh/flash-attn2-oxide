/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

//! Flash-attention forward pass (FA2-style) on `mma.sync` tensor cores, with
//! the feature set of Dao-AILab FlashAttention-2's `mha_fwd`: arbitrary
//! `softmax_scale`, sliding-window / causal / full masking, logit softcapping,
//! ALiBi slopes, a `softmax_lse` output, and independent query/key lengths
//! (GQA head-broadcast is handled host-side). Fixed to head dim 128, f16.
//!
//! Computes `O = softmax(f(Q·Kᵀ)) · V` in a single fused kernel with the
//! online-softmax algorithm: the KV sequence is processed in 64-key tiles,
//! and running row max/sum statistics rescale the output accumulator so the
//! full S×S score matrix never exists in memory. `f` is the score transform:
//! optional softcap `tanh`, scale, optional ALiBi bias, then window masking.
//!
//! Score transform per element (matching flash exactly, see `flash_api.cpp`
//! `set_params_fprop` and `mask.h`/`alibi.h`):
//!   - softcap on:  `s = scale · tanh(raw · tanh_scale)` (host sets
//!     `scale = softcap`, `tanh_scale = softmax_scale / softcap`);
//!   - softcap off: `s = raw · scale` (host sets `scale = softmax_scale`,
//!     `tanh_scale = 0`);
//!   - ALiBi: pure-causal adds `+slope·col`, otherwise `−slope·|row+(sk−sq)−col|`;
//!   - window mask: `col ≥ row+1+(sk−sq)+window_right` or
//!     `col < row+(sk−sq)−window_left` → −∞. Causal ≡ (−1, 0), full ≡ (−1, −1).
//! `softmax_lse = row_max_scaled + ln(row_sum)`.
//!
//! Kernel architecture (one CTA per 64 query rows per (batch, head)):
//! - 4 warps, 128 threads. Each warp owns 16 query rows.
//! - K/V tiles double-buffered in dynamic shared memory: while the tensor
//!   cores consume tile j, `cp.async` streams tile j+1. Four tiles (two K,
//!   two V), 64 rows × 68 u32 each = 68 KiB (host opts into >48 KiB smem).
//! - Q staged once through the first K buffer, then register-resident.
//! - `S = Q·Kᵀ` and `O += P·V` via `mma.sync.m16n8k16` (f16 in, f32 acc);
//!   `P` converted to f16 in registers, no shared round trip.
//!
//! Layout: Q/O are `[bh, seqlen_q, 128]`, K/V `[bh, seqlen_k, 128]`, all
//! row-major f16 (packed two per u32). `seqlen_q`/`seqlen_k` multiples of 64.
//! `lse` is `[bh, seqlen_q]` f32; `alibi` is `[bh]` f32 (a dummy when unused).

use cuda_device::async_copy::cp_async_ca_zfill_16;
use cuda_device::convert::cvt_f16x2_f32;
use cuda_device::device;
use cuda_device::shared::DynamicSharedArray;
use cuda_device::warp::shuffle_xor;
use cuda_device::wmma::{ldmatrix_x2, ldmatrix_x2_trans, ldmatrix_x4, mma_m16n8k16_f32_f16};
use cuda_device::{DisjointSlice, kernel, ptx_asm, thread, warp};
use cuda_host::cuda_module;

/// Head dimension. Fixed at compile time: fragment loops fully unroll.
pub const HEAD_DIM: usize = 128;
/// log2(e) — `fast_exp` computes exp(x) as 2^(x·log2 e); `ln` divides by it.
const LOG2_E: f32 = 1.442_695_04;
/// 1 / log2(e) = ln(2), to turn `lg2` into natural log for the lse.
const LN_2: f32 = 0.693_147_18;
/// Query rows per CTA (16 per warp) and keys per KV tile.
const BLOCK_ROWS: u32 = 64;
const BLOCK_KEYS: u32 = 64;
/// Threads per CTA (4 warps).
const THREADS: u32 = 128;
/// Shared-memory tile row stride in u32 units: 128 f16 = 64 u32, padded
/// by 4 u32 (8 f16) so ldmatrix rows spread across banks.
const SMEM_STRIDE_U32: usize = 68;
/// Bytes per K/V tile (64 rows × 68 u32 × 4 B = 17 408 B).
const TILE_BYTES: usize = 64 * SMEM_STRIDE_U32 * 4;

/// exp(x) via the hardware `ex2.approx` instruction — the standard
/// flash-attention choice (~2 ulp, large negative inputs flush to 0).
#[device]
pub fn fast_exp(x: f32) -> f32 {
    let t = x * LOG2_E;
    let y: f32;
    unsafe {
        ptx_asm!("ex2.approx.f32 %0, %1;", out("=f") y, in("f") t, options(register_only));
    }
    y
}

/// max(a, b) via `max.f32` (avoids libdevice `__nv_fmaxf`, keeping the module
/// on the direct-to-PTX path).
#[device]
pub fn fmax(a: f32, b: f32) -> f32 {
    let out: f32;
    unsafe {
        ptx_asm!("max.f32 %0, %1, %2;", out("=f") out, in("f") a, in("f") b);
    }
    out
}

/// tanh(x) via `tanh.approx.f32` — the same instruction cutlass `fast_tanh`
/// uses, so softcapping matches the reference bit-for-bit up to approx error.
#[device]
pub fn tanh_approx(x: f32) -> f32 {
    let out: f32;
    unsafe {
        ptx_asm!("tanh.approx.f32 %0, %1;", out("=f") out, in("f") x);
    }
    out
}

/// Natural log via `lg2.approx.f32` (× ln 2). Used only for the lse epilogue.
#[device]
pub fn ln_approx(x: f32) -> f32 {
    let l2: f32;
    unsafe {
        ptx_asm!("lg2.approx.f32 %0, %1;", out("=f") l2, in("f") x);
    }
    l2 * LN_2
}

/// |x| via `abs.f32`.
#[device]
pub fn fabs(x: f32) -> f32 {
    let out: f32;
    unsafe {
        ptx_asm!("abs.f32 %0, %1;", out("=f") out, in("f") x);
    }
    out
}

/// The full per-element score transform: softcap → scale → ALiBi → window mask.
/// `row`/`col` are absolute query/key positions; `off = seqlen_k − seqlen_q`.
/// `key_len` is `seqlen_k`: keys at or beyond it are padding and always masked.
#[device]
pub fn score_elem(
    raw: f32,
    row: i32,
    col: i32,
    off: i32,
    key_len: i32,
    scale: f32,
    tanh_scale: f32,
    slope: f32,
    has_alibi: u32,
    alibi_causal: u32,
    window_left: i32,
    window_right: i32,
) -> f32 {
    // softcap: tanh(raw · tanh_scale); off when tanh_scale == 0.
    let x = if tanh_scale > 0.0 {
        tanh_approx(raw * tanh_scale)
    } else {
        raw
    };
    let mut s = x * scale;
    if has_alibi != 0 {
        if alibi_causal != 0 {
            s += slope * (col as f32);
        } else {
            s -= slope * fabs((row + off - col) as f32);
        }
    }
    // Padding keys (from a partial last tile) and the sliding-window / causal
    // mask. -1 means "unbounded" on that side.
    let mask_pad = col >= key_len;
    let mask_right = window_right >= 0 && col >= row + 1 + off + window_right;
    let mask_left = window_left >= 0 && col < row + off - window_left;
    if mask_pad || mask_right || mask_left {
        s = -1.0e30;
    }
    s
}

#[cuda_module]
mod kernels {
    use super::*;

    /// Flash-attention forward: one CTA computes 64 query rows of one
    /// (batch, head). Grid: (seqlen_q/64, bh). 4 warps, 128 threads.
    #[kernel]
    pub unsafe fn flash_attn_fwd(
        q: &[u32],
        k: &[u32],
        v: &[u32],
        mut o: DisjointSlice<u32>,
        mut lse: DisjointSlice<f32>,
        alibi: &[f32],
        scale: f32,
        tanh_scale: f32,
        window_left: i32,
        window_right: i32,
        seqlen_q: u32,
        seqlen_k: u32,
        has_alibi: u32,
        alibi_causal: u32,
    ) {
        unsafe {
            const D_U32: usize = HEAD_DIM / 2; // 64 u32 per row

            // Double-buffered dynamic shared memory: two K tiles + two V tiles.
            let kbuf0 = DynamicSharedArray::<u32, 16>::get();
            let kbuf1 = DynamicSharedArray::<u32, 16>::offset(TILE_BYTES);
            let vbuf0 = DynamicSharedArray::<u32, 16>::offset(2 * TILE_BYTES);
            let vbuf1 = DynamicSharedArray::<u32, 16>::offset(3 * TILE_BYTES);

            let tid = thread::threadIdx_x();
            let warp_id = warp::warp_id();
            let lane_id = tid % 32;
            let q_block = thread::blockIdx_x();
            let bh = thread::blockIdx_y();

            let group = lane_id >> 2;
            let pair = lane_id & 3;

            let q_row_base = q_block * BLOCK_ROWS;
            let warp_row = warp_id * 16;
            let q_bh_base = bh as usize * seqlen_q as usize * D_U32;
            let kv_bh_base = bh as usize * seqlen_k as usize * D_U32;
            let off = seqlen_k as i32 - seqlen_q as i32;
            let slope = if has_alibi != 0 {
                *alibi.get_unchecked(bh as usize)
            } else {
                0.0
            };

            // ── Load Q fragments into registers (staged via kbuf0) ─────
            // Rows past seqlen_q (partial last tile) are zeroed, not loaded:
            // their output/lse are never written, but zeroing keeps the
            // fragments finite so no NaN leaks into the warp reductions.
            let q_frag: [[u32; 4]; 8] = {
                let mut i = tid as usize;
                while i < 64 * D_U32 {
                    let row = i / D_U32;
                    let col = i % D_U32;
                    let qrow = q_row_base as usize + row;
                    let val = if qrow < seqlen_q as usize {
                        q[q_bh_base + qrow * D_U32 + col]
                    } else {
                        0
                    };
                    *kbuf0.add(row * SMEM_STRIDE_U32 + col) = val;
                    i += THREADS as usize;
                }
                thread::sync_threads();

                let a_row = warp_row + (lane_id & 7) + ((lane_id >> 3) & 1) * 8;
                let a_col_half = ((lane_id >> 4) as usize) * 4;
                let base = kbuf0 as *const u32;
                let mut f = [[0u32; 4]; 8];
                let mut kc = 0usize;
                #[unroll]
                while kc < 8 {
                    f[kc] = ldmatrix_x4(
                        base.add(a_row as usize * SMEM_STRIDE_U32 + kc * 8 + a_col_half),
                    );
                    kc += 1;
                }
                thread::sync_threads();
                f
            };

            let mut o_acc = [[0.0f32; 4]; HEAD_DIM / 8];
            let mut m_row = [-1.0e30f32; 2];
            let mut l_row = [0.0f32; 2];

            // Rightmost key any valid row of this Q-tile can attend to (causal /
            // window_right bound), then the number of 64-key tiles that covers.
            // The last tile may be partial when seqlen_k isn't a multiple of 64;
            // its padding keys are masked by `score_elem`.
            let kv_limit = if window_right >= 0 {
                let last_row = (q_row_base + BLOCK_ROWS - 1).min(seqlen_q - 1) as i32;
                (last_row + 1 + off + window_right).clamp(0, seqlen_k as i32) as u32
            } else {
                seqlen_k
            };
            let num_tiles = kv_limit.div_ceil(BLOCK_KEYS);

            macro_rules! stage_tile {
                ($smem:expr, $src:expr, $base:expr) => {{
                    let smem = $smem;
                    let src_ptr = $src;
                    let mut i = tid as usize * 4;
                    while i < 64 * D_U32 {
                        let row = i / D_U32;
                        let col = i % D_U32;
                        let krow = $base as usize + row; // absolute key index
                        let valid = krow < seqlen_k as usize;
                        // Padding keys (partial last tile) clamp their source
                        // in-bounds and copy 0 bytes, so `cp.async` zero-fills
                        // the tile — finite K/V; their scores are masked to -inf.
                        let src_row = if valid { krow } else { seqlen_k as usize - 1 };
                        let g = kv_bh_base + src_row * D_U32 + col;
                        let sz: u32 = if valid { 16 } else { 0 };
                        cp_async_ca_zfill_16(
                            smem.add(row * SMEM_STRIDE_U32 + col),
                            src_ptr.add(g) as *const u8,
                            sz,
                        );
                        i += THREADS as usize * 4;
                    }
                }};
            }

            if num_tiles > 0 {
                stage_tile!(kbuf0, k.as_ptr(), 0u32);
                stage_tile!(vbuf0, v.as_ptr(), 0u32);
                ptx_asm!("cp.async.commit_group;", clobber("memory"));
            }

            let mut j = 0u32;
            while j < num_tiles {
                let odd = (j & 1) == 1;
                let kv_base = j * BLOCK_KEYS;

                if j + 1 < num_tiles {
                    let next_base = (j + 1) * BLOCK_KEYS;
                    let nxt_k = if odd { kbuf0 } else { kbuf1 };
                    let nxt_v = if odd { vbuf0 } else { vbuf1 };
                    stage_tile!(nxt_k, k.as_ptr(), next_base);
                    stage_tile!(nxt_v, v.as_ptr(), next_base);
                    ptx_asm!("cp.async.commit_group;", clobber("memory"));
                    ptx_asm!("cp.async.wait_group 1;", clobber("memory"));
                } else {
                    ptx_asm!("cp.async.wait_group 0;", clobber("memory"));
                }
                thread::sync_threads();

                let k_smem_base = if odd { kbuf1 } else { kbuf0 } as *const u32;
                let v_smem_base = if odd { vbuf1 } else { vbuf0 } as *const u32;

                // ── S = Q · Kᵀ (16 rows × 64 keys per warp) ─────────────
                let mut s = [[0.0f32; 4]; 8];
                let mut kc = 0u32;
                #[unroll]
                while kc < 8 {
                    let a = q_frag[kc as usize];
                    let mut nt = 0u32;
                    #[unroll]
                    while nt < 8 {
                        let l16 = lane_id & 15;
                        let b_row = nt * 8 + (l16 & 7);
                        let b_col_u32 = (kc as usize) * 8 + ((l16 >> 3) as usize) * 4;
                        let b = ldmatrix_x2(
                            k_smem_base.add(b_row as usize * SMEM_STRIDE_U32 + b_col_u32),
                        );
                        s[nt as usize] = mma_m16n8k16_f32_f16(s[nt as usize], a, b);
                        nt += 1;
                    }
                    kc += 1;
                }

                // ── Score transform: softcap, scale, ALiBi, window mask ──
                let row_g0 = (q_row_base + warp_row + group) as i32;
                let row_g1 = row_g0 + 8;
                let key_len = seqlen_k as i32;
                let mut nt = 0u32;
                #[unroll]
                while nt < 8 {
                    let col = (kv_base + nt * 8 + pair * 2) as i32;
                    let f = &mut s[nt as usize];
                    f[0] = score_elem(f[0], row_g0, col, off, key_len, scale, tanh_scale, slope, has_alibi, alibi_causal, window_left, window_right);
                    f[1] = score_elem(f[1], row_g0, col + 1, off, key_len, scale, tanh_scale, slope, has_alibi, alibi_causal, window_left, window_right);
                    f[2] = score_elem(f[2], row_g1, col, off, key_len, scale, tanh_scale, slope, has_alibi, alibi_causal, window_left, window_right);
                    f[3] = score_elem(f[3], row_g1, col + 1, off, key_len, scale, tanh_scale, slope, has_alibi, alibi_causal, window_left, window_right);
                    nt += 1;
                }

                // ── Online softmax ──────────────────────────────────────
                let mut cm0 = -1.0e30f32;
                let mut cm1 = -1.0e30f32;
                let mut nt = 0u32;
                #[unroll]
                while nt < 8 {
                    let f = &s[nt as usize];
                    cm0 = fmax(fmax(cm0, f[0]), f[1]);
                    cm1 = fmax(fmax(cm1, f[2]), f[3]);
                    nt += 1;
                }
                cm0 = fmax(cm0, f32::from_bits(shuffle_xor(cm0.to_bits(), 1)));
                cm0 = fmax(cm0, f32::from_bits(shuffle_xor(cm0.to_bits(), 2)));
                cm1 = fmax(cm1, f32::from_bits(shuffle_xor(cm1.to_bits(), 1)));
                cm1 = fmax(cm1, f32::from_bits(shuffle_xor(cm1.to_bits(), 2)));

                let m_new0 = fmax(m_row[0], cm0);
                let m_new1 = fmax(m_row[1], cm1);
                let alpha0 = fast_exp(m_row[0] - m_new0);
                let alpha1 = fast_exp(m_row[1] - m_new1);
                m_row[0] = m_new0;
                m_row[1] = m_new1;

                let mut d = 0u32;
                #[unroll]
                while d < (HEAD_DIM / 8) as u32 {
                    let f = &mut o_acc[d as usize];
                    f[0] *= alpha0;
                    f[1] *= alpha0;
                    f[2] *= alpha1;
                    f[3] *= alpha1;
                    d += 1;
                }

                let mut cs0 = 0.0f32;
                let mut cs1 = 0.0f32;
                let mut nt = 0u32;
                #[unroll]
                while nt < 8 {
                    let f = &mut s[nt as usize];
                    f[0] = fast_exp(f[0] - m_new0);
                    f[1] = fast_exp(f[1] - m_new0);
                    f[2] = fast_exp(f[2] - m_new1);
                    f[3] = fast_exp(f[3] - m_new1);
                    cs0 += f[0] + f[1];
                    cs1 += f[2] + f[3];
                    nt += 1;
                }
                cs0 += f32::from_bits(shuffle_xor(cs0.to_bits(), 1));
                cs0 += f32::from_bits(shuffle_xor(cs0.to_bits(), 2));
                cs1 += f32::from_bits(shuffle_xor(cs1.to_bits(), 1));
                cs1 += f32::from_bits(shuffle_xor(cs1.to_bits(), 2));
                l_row[0] = l_row[0] * alpha0 + cs0;
                l_row[1] = l_row[1] * alpha1 + cs1;

                // ── O += P · V ──────────────────────────────────────────
                let mut kc = 0u32;
                #[unroll]
                while kc < 4 {
                    let p_lo = &s[(kc * 2) as usize];
                    let p_hi = &s[(kc * 2 + 1) as usize];
                    let a: [u32; 4] = [
                        cvt_f16x2_f32(p_lo[0], p_lo[1]),
                        cvt_f16x2_f32(p_lo[2], p_lo[3]),
                        cvt_f16x2_f32(p_hi[0], p_hi[1]),
                        cvt_f16x2_f32(p_hi[2], p_hi[3]),
                    ];
                    let mut d = 0u32;
                    #[unroll]
                    while d < (HEAD_DIM / 8) as u32 {
                        let l16 = lane_id & 15;
                        let b_row = kc * 16 + l16;
                        let b_col_u32 = (d as usize) * 4;
                        let b = ldmatrix_x2_trans(
                            v_smem_base.add(b_row as usize * SMEM_STRIDE_U32 + b_col_u32),
                        );
                        o_acc[d as usize] = mma_m16n8k16_f32_f16(o_acc[d as usize], a, b);
                        d += 1;
                    }
                    kc += 1;
                }

                thread::sync_threads();
                j += 1;
            }

            // ── Epilogue: O /= l, store f16; write softmax_lse ──────────
            // Guard fully-masked rows (l == 0, e.g. causal with seqlen_q >
            // seqlen_k): emit 0 rather than 0/0 = NaN, and lse = +inf (flash's
            // convention for an empty row).
            let inv_l0 = if l_row[0] > 0.0 { 1.0f32 / l_row[0] } else { 0.0 };
            let inv_l1 = if l_row[1] > 0.0 { 1.0f32 / l_row[1] } else { 0.0 };
            // Rows past seqlen_q (partial last tile) must not be written.
            let orow0 = (q_row_base + warp_row + group) as usize;
            let orow1 = orow0 + 8;
            let valid0 = orow0 < seqlen_q as usize;
            let valid1 = orow1 < seqlen_q as usize;
            let out_row0 = q_bh_base + orow0 * D_U32;
            let out_row1 = q_bh_base + orow1 * D_U32;
            let mut d = 0u32;
            #[unroll]
            while d < (HEAD_DIM / 8) as u32 {
                let f = &o_acc[d as usize];
                let col = (d as usize) * 4 + pair as usize;
                if valid0 {
                    *o.get_unchecked_mut(out_row0 + col) = cvt_f16x2_f32(f[0] * inv_l0, f[1] * inv_l0);
                }
                if valid1 {
                    *o.get_unchecked_mut(out_row1 + col) = cvt_f16x2_f32(f[2] * inv_l1, f[3] * inv_l1);
                }
                d += 1;
            }

            // lse = row_max_scaled + ln(row_sum). Each quad's 4 lanes hold the
            // same row stats; only `pair == 0` writes to avoid duplicate stores.
            if pair == 0 {
                let lse_base = bh as usize * seqlen_q as usize;
                let lse0 = if l_row[0] > 0.0 { m_row[0] + ln_approx(l_row[0]) } else { f32::INFINITY };
                let lse1 = if l_row[1] > 0.0 { m_row[1] + ln_approx(l_row[1]) } else { f32::INFINITY };
                if valid0 {
                    *lse.get_unchecked_mut(lse_base + orow0) = lse0;
                }
                if valid1 {
                    *lse.get_unchecked_mut(lse_base + orow1) = lse1;
                }
            }
        }
    }
}

fn main() {}
