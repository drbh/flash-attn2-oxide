/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

//! Flash-attention forward pass (FA2-style) on `mma.sync` tensor cores, with
//! the feature set of Dao-AILab FlashAttention-2's `mha_fwd`: arbitrary
//! `softmax_scale`, sliding-window / causal / full masking, logit softcapping,
//! ALiBi slopes, a `softmax_lse` output, independent (and non-multiple-of-64)
//! query/key lengths, both f16 and bf16, head dims 32/64/96/128/192/256 (the
//! `HEADDIM_SWITCH` buckets) with any multiple-of-8 real head size zero-filled
//! in-kernel up to its bucket, **kernel-native GQA/MQA** (K/V rows addressed
//! through `kv_head = head / (H/Hk)`), and **strided (zero-copy) `[B, S, H, D]`
//! views**: Q/K/V are addressed through per-tensor batch/seq/head strides, so
//! the host never transposes, pads, or broadcasts.
//!
//! Computes `O = softmax(f(Q·Kᵀ)) · V` in a single fused kernel with the
//! online-softmax algorithm: the KV sequence is processed in 64- or 32-key
//! tiles (a `def_flash_core!` parameter; see the instantiations at the bottom),
//! and running row max/sum statistics rescale the output accumulator so the
//! full S×S score matrix never exists in memory. `f` is the score transform:
//! optional softcap `tanh`, scale, optional ALiBi bias, then window masking.
//! The KV loop visits only the tiles a Q tile can see: it starts at the tile
//! holding the first row's left window bound (`kv_start_tile`, so sliding
//! window is O(S·W), not O(S²)) and stops after the last row's right bound
//! (`kv_limit`). Interior tiles that provably contain no masked element take
//! a lean score transform with the mask comparisons elided (`score_elem_lean`
//! vs the general `score_elem`); only boundary/padding tiles run the masks.
//!
//! Score transform per element (matching flash exactly, see `flash_api.cpp`
//! `set_params_fprop`, `mask.h`, `alibi.h`):
//!   - softcap on:  `s = scale · tanh(raw · tanh_scale)` (host sets
//!     `scale = softcap`, `tanh_scale = softmax_scale / softcap`);
//!   - softcap off: `s = raw · scale` (`tanh_scale = 0`);
//!   - ALiBi: pure-causal adds `+slope·col`, otherwise `−slope·|row+(sk−sq)−col|`;
//!   - mask: keys ≥ `seqlen_k` (partial tile padding), or
//!     `col ≥ row+1+(sk−sq)+window_right`, or `col < row+(sk−sq)−window_left`.
//! `softmax_lse = row_max_scaled + ln(row_sum)`.
//!
//! The compute is a `#[device]` core over raw pointers, monomorphized per head
//! dim *bucket* by `def_flash_core!` (so bucket constants and `#[unroll]` trip
//! counts are literals — the `q_frag`/`o_acc` register tiles never spill); the
//! dtype stays a generic `BF16`. A `#[kernel]` wrapper per (dtype, bucket)
//! selects the instantiation.
//!
//! Layout: grid is `(ceil(seqlen_q/ROWS), B*H)` where `ROWS` is the CTA
//! row-tile height (128 rows / 8 warps / 256 threads for buckets ≥ 96;
//! 64 rows / 4 warps / 128 threads for d32/d64; the `_k32` d96/d128 variants
//! run 128 rows / 4 warps / 128 threads with 32-key tiles and two stacked
//! 16-row row-fragments per warp — ~27/35 KiB smem, so 2 CTAs/SM; the `_k32`
//! d192/d256 variants keep 8 warps and halve only the KV tile, which lets
//! them double-buffer and stop spilling); block `bh` derives
//! `b = bh / H`, `head = bh % H`, `kv_head = head / gqa` (`gqa = H/Hk`). Q, K
//! and V are 16-bit `[B, S, H, D]` (packed two elements per u32) addressed via
//! per-tensor `{batch, seq, head}` strides **in u32 units**; the head dim must
//! be contiguous. The real head size `hs_u32` (`head_size/2`, a multiple of 4)
//! is a runtime parameter ≤ the bucket: staging zero-fills columns ≥ `hs_u32`,
//! which leaves Q·Kᵀ unchanged and makes output tail columns zero, so the
//! epilogue simply skips storing them. O is `[B, seqlen_q, H, head_size]`
//! contiguous in the real head size; `lse` is `[B, H, seqlen_q]` f32; `alibi`
//! is f32 `[H]` or `[B, H]` (`alibi_bs` = 0 or H selects the layout). K/V tiles
//! are double-buffered with `cp.async` prefetch when the two-buffer working set
//! fits the 99 KiB dynamic-smem budget (every shape except the 64-key d192 and
//! d256, which single-buffer — the host selects their `_k32` shapes instead);
//! the host opts into >48 KiB smem. Rows must be 16-byte aligned
//! for `cp.async`: base pointers 16B-aligned, strides multiples of 8 elements
//! (validated on the host).

use cuda_device::async_copy::cp_async_ca_zfill_16;
use cuda_device::convert::cvt_f16x2_f32;
use cuda_device::device;
use cuda_device::shared::DynamicSharedArray;
use cuda_device::warp::shuffle_xor;
use cuda_device::wmma::{
    ldmatrix_x2, ldmatrix_x2_trans, ldmatrix_x4, mma_m16n8k16_f32_bf16, mma_m16n8k16_f32_f16,
};
use cuda_device::{DisjointSlice, kernel, ptx_asm, thread, warp};
use cuda_host::cuda_module;

/// log2(e) — folded into the softmax scale once per CTA so the online softmax
/// runs in the log2 domain and every exponential is a raw `ex2.approx` (no
/// per-element multiply by log2 e).
const LOG2_E: f32 = 1.442_695_04;
/// 1 / log2(e) = ln(2), to convert the log2-domain lse back to natural log.
const LN_2: f32 = 0.693_147_18;
// Keys per KV tile and query rows per CTA are `def_flash_core!` parameters
// (`$keys`, `$rows`, `$rfrags`); see the macro docs.
/// Shared-memory tile row padding in u32: the head-dim row (D/2 u32) is padded
/// by 4 u32 (8 f16) so ldmatrix rows spread across banks.
const SMEM_PAD_U32: usize = 4;
/// Max dynamic shared memory per block on sm_8x/9x (99 KiB). Below this the
/// two-buffer (4-tile) working set fits and the kernel double-buffers.
const SMEM_BUDGET: usize = 101_376;

/// 2^x via the hardware `ex2.approx` instruction. The softmax works in the
/// log2 domain (scores pre-scaled by log2 e), so this IS the exponential.
#[device]
pub fn fast_exp2(x: f32) -> f32 {
    let y: f32;
    unsafe {
        ptx_asm!("ex2.approx.f32 %0, %1;", out("=f") y, in("f") x, options(register_only));
    }
    y
}

/// max(a, b) via `max.f32` (avoids libdevice `__nv_fmaxf`).
#[device]
pub fn fmax(a: f32, b: f32) -> f32 {
    let out: f32;
    unsafe {
        ptx_asm!("max.f32 %0, %1, %2;", out("=f") out, in("f") a, in("f") b);
    }
    out
}

/// tanh(x) via `tanh.approx.f32` — matches cutlass `fast_tanh` (softcap).
#[device]
pub fn tanh_approx(x: f32) -> f32 {
    let out: f32;
    unsafe {
        ptx_asm!("tanh.approx.f32 %0, %1;", out("=f") out, in("f") x);
    }
    out
}

/// log2 via `lg2.approx.f32`. Used only for the lse epilogue, where the
/// log2-domain statistics convert back: `lse = (m + lg2 l) · ln 2`.
#[device]
pub fn lg2_approx(x: f32) -> f32 {
    let l2: f32;
    unsafe {
        ptx_asm!("lg2.approx.f32 %0, %1;", out("=f") l2, in("f") x);
    }
    l2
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

/// Pack two f32 into a bf16x2 (u32), round-to-nearest. cuda-device only ships
/// the ReLU'd and truncating bf16 converts, so emit the plain `cvt.rn` here.
/// Operand order mirrors `cvt_f16x2_f32`: `cvt.rn.bf16x2.f32 d, hi, lo`.
#[device]
pub fn cvt_bf16x2_f32(lo: f32, hi: f32) -> u32 {
    let out: u32;
    unsafe {
        ptx_asm!("cvt.rn.bf16x2.f32 %0, %2, %1;", out("=r") out, in("f") lo, in("f") hi);
    }
    out
}

/// `mma.sync.m16n8k16` with f32 accumulate, dispatched on dtype.
#[device]
pub fn mma<const BF16: bool>(c: [f32; 4], a: [u32; 4], b: [u32; 2]) -> [f32; 4] {
    unsafe {
        if BF16 {
            mma_m16n8k16_f32_bf16(c, a, b)
        } else {
            mma_m16n8k16_f32_f16(c, a, b)
        }
    }
}

/// Pack two f32 into a 16-bit pair (u32), dispatched on dtype.
#[device]
pub fn cvt<const BF16: bool>(lo: f32, hi: f32) -> u32 {
    if BF16 {
        cvt_bf16x2_f32(lo, hi)
    } else {
        cvt_f16x2_f32(lo, hi)
    }
}

/// The full per-element score transform: softcap → scale → ALiBi → mask.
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
    let mask_pad = col >= key_len;
    let mask_right = window_right >= 0 && col >= row + 1 + off + window_right;
    let mask_left = window_left >= 0 && col < row + off - window_left;
    if mask_pad || mask_right || mask_left {
        s = -1.0e30;
    }
    s
}

/// Lean score transform for interior KV tiles that provably contain no masked
/// element (no padding keys, no window/causal boundary for any row of the Q
/// tile — see the per-tile `needs_mask` test in the KV loop): softcap → scale
/// → ALiBi, with the three mask comparisons of `score_elem` elided.
#[device]
pub fn score_elem_lean(
    raw: f32,
    row: i32,
    col: i32,
    off: i32,
    scale: f32,
    tanh_scale: f32,
    slope: f32,
    has_alibi: u32,
    alibi_causal: u32,
) -> f32 {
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
    s
}

/// One CTA computes `$rows` query rows (`16 * $rfrags` per warp) of one
/// (batch, head). Grid: (ceil(seqlen_q/$rows), B*H);
/// `$rows * 2 / $rfrags` threads (`$rows / (16 * $rfrags)` warps). `BF16`
/// selects the tensor-core input dtype and the f32→16-bit pack for `P` and
/// the output.
///
/// Emitted per (head-dim bucket, tile shape) by `def_flash_core!($name, $hd,
/// $nfq, $nfo, $rows, $keys, $rfrags)` so `HEAD_DIM` (`$hd`), `NFRAG_Q =
/// HEAD_DIM/16` (`$nfq`, QKᵀ contraction chunks / Q fragments), `NFRAG_O =
/// HEAD_DIM/8` (`$nfo`, output-dim mma fragments), the CTA row-tile height
/// (`$rows`), the KV-tile width in keys (`$keys`: 64 or 32) and the number of
/// stacked 16-row MMA row-fragments each warp owns (`$rfrags`: 1 or 2) are
/// compile-time literals — the register-tile arrays get concrete lengths and
/// every `#[unroll]` loop has a constant trip count (so `q_frag`/`o_acc` stay in
/// registers). Only the dtype stays a generic (`BF16`), since it drives `if`
/// branches, not bounds. The *real* head size (`hs_u32 ≤ $hd/2`) and all global
/// strides are runtime parameters; the smem tiles stay bucket-sized.
///
/// With `$rfrags = 2` a warp owns 32 query rows as two stacked 16-row
/// row-fragments: `q_frag`/`s`/`o_acc`/`m_row`/`l_row` gain an `rf` axis
/// (flattened into the arrays), while each staged K/V fragment (`ldmatrix` of
/// K for S, of V for P·V) is loaded once and fed to both row-fragments' mmas —
/// halving smem traffic per warp relative to running two 16-row warps.
macro_rules! def_flash_core {
    ($name:ident, $hd:literal, $nfq:literal, $nfo:literal, $rows:literal, $keys:literal, $rfrags:literal) => {
        #[device]
        pub unsafe fn $name<const BF16: bool>(
            q: *const u32,
            k: *const u32,
            v: *const u32,
            o: *mut u32,
            lse: *mut f32,
            alibi: *const f32,
            scale: f32,
            tanh_scale: f32,
            window_left: i32,
            window_right: i32,
            seqlen_q: u32,
            seqlen_k: u32,
            has_alibi: u32,
            alibi_causal: u32,
            h: u32,
            gqa: u32,
            hs_u32: u32,
            q_bs: u32,
            q_ss: u32,
            q_hs: u32,
            k_bs: u32,
            k_ss: u32,
            k_hs: u32,
            v_bs: u32,
            v_ss: u32,
            v_hs: u32,
            alibi_bs: u32,
        ) {
            unsafe {
                const BLOCK_ROWS: u32 = $rows; // query rows per CTA (16 * RFRAGS per warp)
                const KEYS: u32 = $keys; // keys per KV tile
                const RFRAGS: usize = $rfrags; // stacked 16-row MMA row-fragments per warp
                const THREADS: u32 = $rows * 2 / $rfrags; // 32 threads per 16*RFRAGS-row warp
                const NKT: usize = $keys / 8; // S/P n-tiles (8 keys each) per row-fragment
                const PV_CHUNKS: usize = $keys / 16; // P·V contraction chunks (16 keys each)
                let d_u32 = $hd / 2; // u32 per row (two f16 packed per u32)
                let smem_stride = d_u32 + SMEM_PAD_U32; // padded row stride in u32
                let tile_bytes = KEYS as usize * smem_stride * 4; // one K or V tile, bytes
                // Double-buffer K/V (4 tiles) when the working set fits the smem budget;
                // otherwise single-buffer (2 tiles) for the large head dims. `double` is
                // a compile-time constant per instantiation, so only one path survives.
                let double = 4 * tile_bytes <= SMEM_BUDGET;

                // Tile layout in dynamic smem: [K0][V0]([K1][V1] only when double).
                let vbuf0_off = if double { 2 * tile_bytes } else { tile_bytes };
                let kbuf0 = DynamicSharedArray::<u32, 16>::get();
                let vbuf0 = DynamicSharedArray::<u32, 16>::offset(vbuf0_off);
                let kbuf1 = DynamicSharedArray::<u32, 16>::offset(tile_bytes); // double only
                let vbuf1 = DynamicSharedArray::<u32, 16>::offset(3 * tile_bytes); // double only

                let tid = thread::threadIdx_x();
                let warp_id = warp::warp_id();
                let lane_id = tid % 32;
                let q_block = thread::blockIdx_x();
                let bh = thread::blockIdx_y();

                let group = lane_id >> 2;
                let pair = lane_id & 3;

                let q_row_base = q_block * BLOCK_ROWS;
                let warp_row = warp_id * 16 * RFRAGS as u32;

                // Decompose the grid.y block index into (batch, head, kv_head) and form
                // per-tensor base offsets from the runtime strides (u32 units). O is
                // written [B, seqlen_q, H, head_size] contiguous in the real head size.
                let b = bh / h;
                let head = bh % h;
                let kv_head = head / gqa;
                let q_base = b as usize * q_bs as usize + head as usize * q_hs as usize;
                let k_base = b as usize * k_bs as usize + kv_head as usize * k_hs as usize;
                let v_base = b as usize * v_bs as usize + kv_head as usize * v_hs as usize;
                let o_ss = h as usize * hs_u32 as usize; // O seq stride (u32)
                let o_base =
                    b as usize * seqlen_q as usize * o_ss + head as usize * hs_u32 as usize;
                let off = seqlen_k as i32 - seqlen_q as i32;
                let slope = if has_alibi != 0 {
                    *alibi.add(b as usize * alibi_bs as usize + head as usize)
                } else {
                    0.0
                };

                // Fold log2(e) into the scale once, so scores — and the m/l running
                // statistics — live in the log2 domain: every exponential below is a
                // raw `ex2.approx` with no per-element multiply, and the epilogue
                // converts back (`lse = (m + lg2 l) · ln 2`). Exact for both score
                // paths (the `scale` multiply applies after the softcap tanh), and the
                // ALiBi slope is pre-multiplied so the bias, added after scaling,
                // lands in the same domain. The mask value −1e30 needs no change.
                let scale = scale * LOG2_E;
                let slope = slope * LOG2_E;

                // ── Load Q fragments into registers (staged via smem from kbuf0) ─────
                // BLOCK_ROWS rows × smem_stride staged contiguously from kbuf0: this may
                // span several K/V tile slots (all four at 128 rows × 32-key tiles) —
                // safe because staging completes (barrier) before the KV loop touches
                // the buffers, and the total smem allocation always covers
                // BLOCK_ROWS × smem_stride (see `flash_smem_bytes` on the host). Rows
                // past seqlen_q (partial last tile) are zeroed, not
                // loaded: their output/lse are never written, but zeroing keeps the
                // fragments finite. Columns ≥ hs_u32 (bucket padding past the real head
                // size) are zeroed too, so the padded tail contributes nothing to Q·Kᵀ.
                let q_frag: [[u32; 4]; RFRAGS * $nfq] = {
                    let mut i = tid as usize;
                    while i < BLOCK_ROWS as usize * d_u32 {
                        let row = i / d_u32;
                        let col = i % d_u32;
                        let qrow = q_row_base as usize + row;
                        let val = if qrow < seqlen_q as usize && col < hs_u32 as usize {
                            *q.add(q_base + qrow * q_ss as usize + col)
                        } else {
                            0
                        };
                        *kbuf0.add(row * smem_stride + col) = val;
                        i += THREADS as usize;
                    }
                    thread::sync_threads();

                    let a_row = warp_row + (lane_id & 7) + ((lane_id >> 3) & 1) * 8;
                    let a_col_half = ((lane_id >> 4) as usize) * 4;
                    let base = kbuf0 as *const u32;
                    let mut f = [[0u32; 4]; RFRAGS * $nfq];
                    let mut rf = 0usize;
                    #[unroll]
                    while rf < RFRAGS {
                        let row = a_row as usize + rf * 16;
                        let mut kc = 0usize;
                        #[unroll]
                        while kc < $nfq {
                            f[rf * $nfq + kc] =
                                ldmatrix_x4(base.add(row * smem_stride + kc * 8 + a_col_half));
                            kc += 1;
                        }
                        rf += 1;
                    }
                    thread::sync_threads();
                    f
                };

                let mut o_acc = [[0.0f32; 4]; RFRAGS * $nfo];
                let mut m_row = [-1.0e30f32; 2 * RFRAGS];
                let mut l_row = [0.0f32; 2 * RFRAGS];

                // Rightmost key any valid row of this Q-tile can attend to, then the
                // number of 64-key tiles covering it. The last tile may be partial when
                // seqlen_k isn't a multiple of 64; its padding keys are masked.
                let kv_limit = if window_right >= 0 {
                    let last_row = (q_row_base + BLOCK_ROWS - 1).min(seqlen_q - 1) as i32;
                    (last_row + 1 + off + window_right).clamp(0, seqlen_k as i32) as u32
                } else {
                    seqlen_k
                };
                let num_tiles = kv_limit.div_ceil(KEYS);

                // Mirror bound: the leftmost key any row of this Q-tile can attend to.
                // The left-window mask is `col < row + off - window_left`, loosest for
                // the tile's FIRST query row, so every tile strictly left of
                // `q_row_base + off - window_left` is fully masked for every row and
                // contributes nothing (exp(-inf) = 0 leaves the online-softmax state
                // untouched). Skipping them makes sliding-window attention O(S·W)
                // instead of O(S²). `window_left < 0` means unbounded — start at 0.
                let kv_start_tile = if window_left >= 0 {
                    let first =
                        (q_row_base as i32 + off - window_left).clamp(0, seqlen_k as i32) as u32;
                    first / KEYS
                } else {
                    0
                };

                // Stage one KEYS-key tile of K or V into smem. `$gbase`/`$sstride` are the
                // tensor's (batch, kv_head) base offset and seq stride in u32 units.
                // A 16-byte chunk (4 u32 = 8 elements) is zero-filled (`cp.async` with
                // 0 copy bytes, source clamped in-bounds) when its key row is padding
                // (≥ seqlen_k) or its columns are past the real head size (≥ hs_u32 —
                // chunks never straddle it since hs_u32 % 4 == 0). Zero K columns leave
                // Q·Kᵀ unchanged; zero V columns zero the output tail; padding keys'
                // scores are masked to -inf.
                macro_rules! stage_tile {
                    ($smem:expr, $src:expr, $base:expr, $gbase:expr, $sstride:expr) => {{
                        let smem = $smem;
                        let src_ptr = $src;
                        let mut i = tid as usize * 4;
                        while i < KEYS as usize * d_u32 {
                            let row = i / d_u32;
                            let col = i % d_u32;
                            let krow = $base as usize + row; // absolute key index
                            let row_ok = krow < seqlen_k as usize;
                            let col_ok = col < hs_u32 as usize;
                            let src_row = if row_ok { krow } else { seqlen_k as usize - 1 };
                            let src_col = if col_ok { col } else { 0 };
                            let g = $gbase + src_row * $sstride as usize + src_col;
                            let sz: u32 = if row_ok && col_ok { 16 } else { 0 };
                            // `.ca` (cache in L1) beats an L1-bypassing `.cg` here,
                            // unlike the reference: `.cg` measured +1% at d128 and
                            // +4–7% at d192/d256 (K/V lines get L1 reuse across the
                            // GQA/multi-CTA residents of an SM).
                            cp_async_ca_zfill_16(
                                smem.add(row * smem_stride + col),
                                src_ptr.add(g) as *const u8,
                                sz,
                            );
                            i += THREADS as usize * 4;
                        }
                    }};
                }

                if double && kv_start_tile < num_tiles {
                    stage_tile!(kbuf0, k, kv_start_tile * KEYS, k_base, k_ss);
                    stage_tile!(vbuf0, v, kv_start_tile * KEYS, v_base, v_ss);
                    ptx_asm!("cp.async.commit_group;", clobber("memory"));
                }

                let mut j = kv_start_tile;
                while j < num_tiles {
                    let kv_base = j * KEYS;

                    let (k_smem_base, v_smem_base): (*const u32, *const u32) = if double {
                        // Buffer parity counts from the first processed tile so it
                        // matches the primed buffer (kbuf0/vbuf0 hold kv_start_tile).
                        // Note: K(j)/V(j) were prefetched a full iteration ago in one
                        // fused commit group; splitting K and V into separate groups
                        // (wait K → S → wait V → P·V) measured ~4% SLOWER here — the
                        // overlap already exists and the extra wait+barrier just cost.
                        let odd = ((j - kv_start_tile) & 1) == 1;
                        if j + 1 < num_tiles {
                            let next_base = (j + 1) * KEYS;
                            let nxt_k = if odd { kbuf0 } else { kbuf1 };
                            let nxt_v = if odd { vbuf0 } else { vbuf1 };
                            stage_tile!(nxt_k, k, next_base, k_base, k_ss);
                            stage_tile!(nxt_v, v, next_base, v_base, v_ss);
                            ptx_asm!("cp.async.commit_group;", clobber("memory"));
                            ptx_asm!("cp.async.wait_group 1;", clobber("memory"));
                        } else {
                            ptx_asm!("cp.async.wait_group 0;", clobber("memory"));
                        }
                        thread::sync_threads();
                        let kb = if odd { kbuf1 } else { kbuf0 };
                        let vb = if odd { vbuf1 } else { vbuf0 };
                        (kb as *const u32, vb as *const u32)
                    } else {
                        // Single-buffer: stage this tile, wait, compute, then the loop's
                        // trailing barrier lets the next iteration overwrite the tile.
                        // Splitting K and V into separate groups (wait K → S → wait V →
                        // P·V) also measured slower here (d192 +2%, d256 neutral).
                        stage_tile!(kbuf0, k, kv_base, k_base, k_ss);
                        stage_tile!(vbuf0, v, kv_base, v_base, v_ss);
                        ptx_asm!("cp.async.commit_group;", clobber("memory"));
                        ptx_asm!("cp.async.wait_group 0;", clobber("memory"));
                        thread::sync_threads();
                        (kbuf0 as *const u32, vbuf0 as *const u32)
                    };

                    // ── S = Q · Kᵀ (16*RFRAGS rows × KEYS keys per warp) ─────
                    // Each K fragment is loaded once and fed to every row-fragment's
                    // mma (the rf loop is innermost), so RFRAGS = 2 halves the
                    // ldmatrix traffic per row relative to two 16-row warps.
                    let mut s = [[0.0f32; 4]; RFRAGS * NKT];
                    let mut kc = 0usize;
                    #[unroll]
                    while kc < $nfq {
                        let mut nt = 0usize;
                        #[unroll]
                        while nt < NKT {
                            let l16 = (lane_id & 15) as usize;
                            let b_row = nt * 8 + (l16 & 7);
                            let b_col_u32 = kc * 8 + (l16 >> 3) * 4;
                            let b = ldmatrix_x2(k_smem_base.add(b_row * smem_stride + b_col_u32));
                            let mut rf = 0usize;
                            #[unroll]
                            while rf < RFRAGS {
                                s[rf * NKT + nt] =
                                    mma::<BF16>(s[rf * NKT + nt], q_frag[rf * $nfq + kc], b);
                                rf += 1;
                            }
                            nt += 1;
                        }
                        kc += 1;
                    }

                    // ── Score transform: softcap, scale, ALiBi, window mask ──
                    // A tile can contain a masked element only if it has padding keys
                    // (kv_base + 64 > seqlen_k) or straddles a window/causal boundary
                    // for some row of the Q tile: the right bound `col ≥ row+1+off+wr`
                    // is loosest for the tile's first row, the left bound
                    // `col < row+off−wl` for its last. Every operand is warp-uniform,
                    // so the branch is divergence-free; interior tiles (the vast
                    // majority in causal/windowed workloads) skip the three mask
                    // comparisons per element via the lean transform.
                    let warp_row_g = (q_row_base + warp_row + group) as i32;
                    let key_len = seqlen_k as i32;
                    let needs_mask = kv_base + KEYS > seqlen_k
                        || (window_right >= 0
                            && (kv_base + KEYS - 1) as i32
                                >= q_row_base as i32 + 1 + off + window_right)
                        || (window_left >= 0
                            && (kv_base as i32)
                                < (q_row_base + BLOCK_ROWS - 1) as i32 + off - window_left);
                    if needs_mask {
                        let mut rf = 0usize;
                        #[unroll]
                        while rf < RFRAGS {
                            let row_g0 = warp_row_g + (rf as i32) * 16;
                            let row_g1 = row_g0 + 8;
                            let mut nt = 0usize;
                            #[unroll]
                            while nt < NKT {
                                let col = (kv_base as usize + nt * 8 + pair as usize * 2) as i32;
                                let f = &mut s[rf * NKT + nt];
                                f[0] = score_elem(
                                    f[0],
                                    row_g0,
                                    col,
                                    off,
                                    key_len,
                                    scale,
                                    tanh_scale,
                                    slope,
                                    has_alibi,
                                    alibi_causal,
                                    window_left,
                                    window_right,
                                );
                                f[1] = score_elem(
                                    f[1],
                                    row_g0,
                                    col + 1,
                                    off,
                                    key_len,
                                    scale,
                                    tanh_scale,
                                    slope,
                                    has_alibi,
                                    alibi_causal,
                                    window_left,
                                    window_right,
                                );
                                f[2] = score_elem(
                                    f[2],
                                    row_g1,
                                    col,
                                    off,
                                    key_len,
                                    scale,
                                    tanh_scale,
                                    slope,
                                    has_alibi,
                                    alibi_causal,
                                    window_left,
                                    window_right,
                                );
                                f[3] = score_elem(
                                    f[3],
                                    row_g1,
                                    col + 1,
                                    off,
                                    key_len,
                                    scale,
                                    tanh_scale,
                                    slope,
                                    has_alibi,
                                    alibi_causal,
                                    window_left,
                                    window_right,
                                );
                                nt += 1;
                            }
                            rf += 1;
                        }
                    } else {
                        let mut rf = 0usize;
                        #[unroll]
                        while rf < RFRAGS {
                            let row_g0 = warp_row_g + (rf as i32) * 16;
                            let row_g1 = row_g0 + 8;
                            let mut nt = 0usize;
                            #[unroll]
                            while nt < NKT {
                                let col = (kv_base as usize + nt * 8 + pair as usize * 2) as i32;
                                let f = &mut s[rf * NKT + nt];
                                f[0] = score_elem_lean(
                                    f[0],
                                    row_g0,
                                    col,
                                    off,
                                    scale,
                                    tanh_scale,
                                    slope,
                                    has_alibi,
                                    alibi_causal,
                                );
                                f[1] = score_elem_lean(
                                    f[1],
                                    row_g0,
                                    col + 1,
                                    off,
                                    scale,
                                    tanh_scale,
                                    slope,
                                    has_alibi,
                                    alibi_causal,
                                );
                                f[2] = score_elem_lean(
                                    f[2],
                                    row_g1,
                                    col,
                                    off,
                                    scale,
                                    tanh_scale,
                                    slope,
                                    has_alibi,
                                    alibi_causal,
                                );
                                f[3] = score_elem_lean(
                                    f[3],
                                    row_g1,
                                    col + 1,
                                    off,
                                    scale,
                                    tanh_scale,
                                    slope,
                                    has_alibi,
                                    alibi_causal,
                                );
                                nt += 1;
                            }
                            rf += 1;
                        }
                    }

                    // ── Online softmax (per row-fragment) ───────────────────
                    // P packed to 16-bit pairs, filled by the exp loop below and
                    // consumed as P·V's A fragments.
                    let mut p_pack = [[0u32; 2]; RFRAGS * NKT];
                    let mut rf = 0usize;
                    #[unroll]
                    while rf < RFRAGS {
                        let mut cm0 = -1.0e30f32;
                        let mut cm1 = -1.0e30f32;
                        let mut nt = 0usize;
                        #[unroll]
                        while nt < NKT {
                            let f = &s[rf * NKT + nt];
                            cm0 = fmax(fmax(cm0, f[0]), f[1]);
                            cm1 = fmax(fmax(cm1, f[2]), f[3]);
                            nt += 1;
                        }
                        cm0 = fmax(cm0, f32::from_bits(shuffle_xor(cm0.to_bits(), 1)));
                        cm0 = fmax(cm0, f32::from_bits(shuffle_xor(cm0.to_bits(), 2)));
                        cm1 = fmax(cm1, f32::from_bits(shuffle_xor(cm1.to_bits(), 1)));
                        cm1 = fmax(cm1, f32::from_bits(shuffle_xor(cm1.to_bits(), 2)));

                        let m_new0 = fmax(m_row[rf * 2], cm0);
                        let m_new1 = fmax(m_row[rf * 2 + 1], cm1);
                        let alpha0 = fast_exp2(m_row[rf * 2] - m_new0);
                        let alpha1 = fast_exp2(m_row[rf * 2 + 1] - m_new1);
                        m_row[rf * 2] = m_new0;
                        m_row[rf * 2 + 1] = m_new1;

                        // d256 only ($nfo = 32): skip the $nfo-deep accumulator
                        // rescale when both rows' running max was unchanged.
                        // ex2.approx(0) is exactly 1.0, so the test is exact and the
                        // skipped multiplies are identity. d256's o_acc runs at the
                        // 255-reg limit (its 64-key shape partially spilled), so
                        // eliding the loop skips spill traffic too — measured 6–9%
                        // faster; everywhere else the same guard measured SLOWER
                        // (d128 +3%, d192 +6%, d128_k32 −5–9%: the branch defeats
                        // ptxas's interleaving of the multiplies), so it compile-time
                        // folds away there. Per-row stats make the predicate
                        // per-thread, not warp-uniform; after the softmax stabilizes
                        // whole warps take the skip together anyway.
                        let guard_rescale = $nfo >= 32;
                        if !guard_rescale || alpha0 != 1.0 || alpha1 != 1.0 {
                            let mut d = 0usize;
                            #[unroll]
                            while d < $nfo {
                                let f = &mut o_acc[rf * $nfo + d];
                                f[0] *= alpha0;
                                f[1] *= alpha0;
                                f[2] *= alpha1;
                                f[3] *= alpha1;
                                d += 1;
                            }
                        }

                        // Exponentiate and pack P to 16-bit in one pass: the packed
                        // halves (2 u32 per n-tile) are what P·V's mma consumes, and
                        // packing here — instead of in the P·V loop — halves the live
                        // register footprint of P between the softmax and P·V
                        // (RFRAGS·NKT·4 f32 → RFRAGS·NKT·2 u32), which is what lets
                        // the 255-reg k32 shape (and the spilling d192/d256) breathe.
                        let mut cs0 = 0.0f32;
                        let mut cs1 = 0.0f32;
                        let mut nt = 0usize;
                        #[unroll]
                        while nt < NKT {
                            let f = &s[rf * NKT + nt];
                            let e0 = fast_exp2(f[0] - m_new0);
                            let e1 = fast_exp2(f[1] - m_new0);
                            let e2 = fast_exp2(f[2] - m_new1);
                            let e3 = fast_exp2(f[3] - m_new1);
                            cs0 += e0 + e1;
                            cs1 += e2 + e3;
                            p_pack[rf * NKT + nt] = [cvt::<BF16>(e0, e1), cvt::<BF16>(e2, e3)];
                            nt += 1;
                        }
                        cs0 += f32::from_bits(shuffle_xor(cs0.to_bits(), 1));
                        cs0 += f32::from_bits(shuffle_xor(cs0.to_bits(), 2));
                        cs1 += f32::from_bits(shuffle_xor(cs1.to_bits(), 1));
                        cs1 += f32::from_bits(shuffle_xor(cs1.to_bits(), 2));
                        l_row[rf * 2] = l_row[rf * 2] * alpha0 + cs0;
                        l_row[rf * 2 + 1] = l_row[rf * 2 + 1] * alpha1 + cs1;
                        rf += 1;
                    }

                    // ── O += P · V ──────────────────────────────────────────
                    // Like S = Q·Kᵀ, each V fragment is loaded once and consumed by
                    // every row-fragment's mma (rf innermost). The A fragments are the
                    // packed P halves from the exp loop above: chunk kc's 16-key A is
                    // n-tiles 2kc (rows 0/8) and 2kc+1 (rows 0/8 of keys +8).
                    let mut kc = 0usize;
                    #[unroll]
                    while kc < PV_CHUNKS {
                        let mut a = [[0u32; 4]; RFRAGS];
                        let mut rf = 0usize;
                        #[unroll]
                        while rf < RFRAGS {
                            let p_lo = &p_pack[rf * NKT + kc * 2];
                            let p_hi = &p_pack[rf * NKT + kc * 2 + 1];
                            a[rf] = [p_lo[0], p_lo[1], p_hi[0], p_hi[1]];
                            rf += 1;
                        }
                        let mut d = 0usize;
                        #[unroll]
                        while d < $nfo {
                            let l16 = (lane_id & 15) as usize;
                            let b_row = kc * 16 + l16;
                            let b_col_u32 = d * 4;
                            let b =
                                ldmatrix_x2_trans(v_smem_base.add(b_row * smem_stride + b_col_u32));
                            let mut rf = 0usize;
                            #[unroll]
                            while rf < RFRAGS {
                                o_acc[rf * $nfo + d] = mma::<BF16>(o_acc[rf * $nfo + d], a[rf], b);
                                rf += 1;
                            }
                            d += 1;
                        }
                        kc += 1;
                    }

                    thread::sync_threads();
                    j += 1;
                }

                // ── Epilogue: O /= l, store; write softmax_lse ──────────────
                // Guard fully-masked rows (l == 0): emit 0 / lse = +inf like flash.
                let mut rf = 0usize;
                #[unroll]
                while rf < RFRAGS {
                    let inv_l0 = if l_row[rf * 2] > 0.0 {
                        1.0f32 / l_row[rf * 2]
                    } else {
                        0.0
                    };
                    let inv_l1 = if l_row[rf * 2 + 1] > 0.0 {
                        1.0f32 / l_row[rf * 2 + 1]
                    } else {
                        0.0
                    };
                    // Rows past seqlen_q (partial last tile) must not be written; columns
                    // ≥ hs_u32 (bucket padding — all zero by construction) are not stored,
                    // since O is allocated in the real head size.
                    let orow0 = (q_row_base + warp_row + group) as usize + rf * 16;
                    let orow1 = orow0 + 8;
                    let valid0 = orow0 < seqlen_q as usize;
                    let valid1 = orow1 < seqlen_q as usize;
                    let out_row0 = o_base + orow0 * o_ss;
                    let out_row1 = o_base + orow1 * o_ss;
                    let mut d = 0usize;
                    #[unroll]
                    while d < $nfo {
                        let f = &o_acc[rf * $nfo + d];
                        let col = d * 4 + pair as usize;
                        if col < hs_u32 as usize {
                            if valid0 {
                                *o.add(out_row0 + col) = cvt::<BF16>(f[0] * inv_l0, f[1] * inv_l0);
                            }
                            if valid1 {
                                *o.add(out_row1 + col) = cvt::<BF16>(f[2] * inv_l1, f[3] * inv_l1);
                            }
                        }
                        d += 1;
                    }

                    // lse = row_max_scaled + ln(row_sum), computed from the log2-domain
                    // statistics as (m + lg2 l) · ln 2. Each quad's 4 lanes hold the same
                    // row stats; only `pair == 0` writes to avoid duplicate stores.
                    if pair == 0 {
                        let lse_base = bh as usize * seqlen_q as usize;
                        let lse0 = if l_row[rf * 2] > 0.0 {
                            (m_row[rf * 2] + lg2_approx(l_row[rf * 2])) * LN_2
                        } else {
                            f32::INFINITY
                        };
                        let lse1 = if l_row[rf * 2 + 1] > 0.0 {
                            (m_row[rf * 2 + 1] + lg2_approx(l_row[rf * 2 + 1])) * LN_2
                        } else {
                            f32::INFINITY
                        };
                        if valid0 {
                            *lse.add(lse_base + orow0) = lse0;
                        }
                        if valid1 {
                            *lse.add(lse_base + orow1) = lse1;
                        }
                    }
                    rf += 1;
                }
            }
        }
    };
}

// One monomorphic core per (head-dim bucket, tile shape):
// ($name, D, D/16, D/8, rows, keys, rfrags). Each is dtype-generic
// (`::<false>` f16 / `::<true>` bf16). Double-buffers K/V when the 4-tile
// working set fits `SMEM_BUDGET` (all shapes but 64-key d192/d256), else
// single-buffers.
//
// Tile shape per bucket (must match `flash_tile` in `src/lib.rs`):
// d96..d256 use the 128-row / 8-warp / 64-key CTA tile — each staged K/V tile
// is reused by all 8 warps (half the K/V global traffic, 2× the compute per
// tile to hide the cp.async prefetch behind, 8 resident warps on the 1-CTA/SM
// smem footprint). d32/d64 keep the 64-row / 4-warp / 64-key tile: their small
// smem footprint already fits 2+ CTAs/SM at 128 threads, and forcing 256
// threads drops them to 1 CTA/SM (register-bound) — measured slower on the
// 4090.
//
// The d96/d128 `_k32` variants are the sm86/89 non-causal shape from the C++
// `run_mha_fwd_hdim128`: 128 rows / 4 warps / 32-key tiles, each warp owning
// two stacked 16-row row-fragments. The double-buffered 4-tile working set is
// ~27/35 KiB so TWO CTAs co-reside per SM (the 64-key d128 shape is 1 CTA/SM
// two ways: 68 KiB smem and 256 threads × 237 regs). The host selects the d96
// one for non-causal, non-windowed launches on grids that reach 2 CTAs/SM
// (255 regs, zero spill — measured +7%); the d128 one is compiled but NOT
// selected: its q_frag+o_acc register set (~192 before temporaries) drives
// ptxas to 255 regs with ~0.5 KiB of spill, which eats the co-residency win
// (break-even at large grids, ~0.65x at 1-CTA/SM grids). Freeing d128's 64
// q_frag registers needs Q staged in unpadded/swizzled smem like the C++
// 48 KiB Q+K+V layout — see PARITY.md item 1.
//
// These are the buckets Dao-AILab's `HEADDIM_SWITCH` compiles; arbitrary
// multiple-of-8 head sizes ≤ 256 run in the next bucket up with the staging
// zero-filling the tail columns (no host-side padding).
def_flash_core!(flash_attn_core_d32, 32, 2, 4, 64, 64, 1);
def_flash_core!(flash_attn_core_d64, 64, 4, 8, 64, 64, 1);
def_flash_core!(flash_attn_core_d96, 96, 6, 12, 128, 64, 1);
def_flash_core!(flash_attn_core_d128, 128, 8, 16, 128, 64, 1);
def_flash_core!(flash_attn_core_d192, 192, 12, 24, 128, 64, 1);
def_flash_core!(flash_attn_core_d256, 256, 16, 32, 128, 64, 1);
def_flash_core!(flash_attn_core_d96_k32, 96, 6, 12, 128, 32, 2);
def_flash_core!(flash_attn_core_d128_k32, 128, 8, 16, 128, 32, 2);
// d192/d256 `_k32`: same 128-row / 8-warp CTA as their default shape, but
// 32-key tiles (rfrags stays 1). The halved tile makes the 4-tile working set
// fit the smem budget, so these DOUBLE-buffer where the 64-key shapes must
// single-buffer, and the live S/P fragment set halves (their 64-key shapes run
// at 255 regs with ptxas spill).
def_flash_core!(flash_attn_core_d192_k32, 192, 12, 24, 128, 32, 1);
def_flash_core!(flash_attn_core_d256_k32, 256, 16, 32, 128, 32, 1);

/// One `#[kernel]` entry point per (dtype, head-dim bucket, tile shape): the
/// default shape per bucket plus the `_k32` (128-row / 4-warp / 32-key) d96 and
/// d128 variants the host selects for non-causal, non-windowed launches. Each
/// is a thin wrapper dispatching into the matching core. Written
/// out rather than macro-generated: `#[cuda_module]` collects kernels from
/// parsed module items and would not see functions hidden inside an unexpanded
/// `macro_rules!` invocation. Grid (ceil(seqlen_q/ROWS), B*H) with
/// ROWS*2/RFRAGS threads (see the `def_flash_core!` invocations).
/// Strides are in u32 units (element pairs); see the module docs for the
/// parameter contract.
#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    pub unsafe fn flash_attn_fwd_d32(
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
        h: u32,
        gqa: u32,
        hs_u32: u32,
        q_bs: u32,
        q_ss: u32,
        q_hs: u32,
        k_bs: u32,
        k_ss: u32,
        k_hs: u32,
        v_bs: u32,
        v_ss: u32,
        v_hs: u32,
        alibi_bs: u32,
    ) {
        unsafe {
            flash_attn_core_d32::<false>(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                o.as_mut_ptr(),
                lse.as_mut_ptr(),
                alibi.as_ptr(),
                scale,
                tanh_scale,
                window_left,
                window_right,
                seqlen_q,
                seqlen_k,
                has_alibi,
                alibi_causal,
                h,
                gqa,
                hs_u32,
                q_bs,
                q_ss,
                q_hs,
                k_bs,
                k_ss,
                k_hs,
                v_bs,
                v_ss,
                v_hs,
                alibi_bs,
            );
        }
    }

    #[kernel]
    pub unsafe fn flash_attn_fwd_d32_bf16(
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
        h: u32,
        gqa: u32,
        hs_u32: u32,
        q_bs: u32,
        q_ss: u32,
        q_hs: u32,
        k_bs: u32,
        k_ss: u32,
        k_hs: u32,
        v_bs: u32,
        v_ss: u32,
        v_hs: u32,
        alibi_bs: u32,
    ) {
        unsafe {
            flash_attn_core_d32::<true>(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                o.as_mut_ptr(),
                lse.as_mut_ptr(),
                alibi.as_ptr(),
                scale,
                tanh_scale,
                window_left,
                window_right,
                seqlen_q,
                seqlen_k,
                has_alibi,
                alibi_causal,
                h,
                gqa,
                hs_u32,
                q_bs,
                q_ss,
                q_hs,
                k_bs,
                k_ss,
                k_hs,
                v_bs,
                v_ss,
                v_hs,
                alibi_bs,
            );
        }
    }

    #[kernel]
    pub unsafe fn flash_attn_fwd_d64(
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
        h: u32,
        gqa: u32,
        hs_u32: u32,
        q_bs: u32,
        q_ss: u32,
        q_hs: u32,
        k_bs: u32,
        k_ss: u32,
        k_hs: u32,
        v_bs: u32,
        v_ss: u32,
        v_hs: u32,
        alibi_bs: u32,
    ) {
        unsafe {
            flash_attn_core_d64::<false>(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                o.as_mut_ptr(),
                lse.as_mut_ptr(),
                alibi.as_ptr(),
                scale,
                tanh_scale,
                window_left,
                window_right,
                seqlen_q,
                seqlen_k,
                has_alibi,
                alibi_causal,
                h,
                gqa,
                hs_u32,
                q_bs,
                q_ss,
                q_hs,
                k_bs,
                k_ss,
                k_hs,
                v_bs,
                v_ss,
                v_hs,
                alibi_bs,
            );
        }
    }

    #[kernel]
    pub unsafe fn flash_attn_fwd_d64_bf16(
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
        h: u32,
        gqa: u32,
        hs_u32: u32,
        q_bs: u32,
        q_ss: u32,
        q_hs: u32,
        k_bs: u32,
        k_ss: u32,
        k_hs: u32,
        v_bs: u32,
        v_ss: u32,
        v_hs: u32,
        alibi_bs: u32,
    ) {
        unsafe {
            flash_attn_core_d64::<true>(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                o.as_mut_ptr(),
                lse.as_mut_ptr(),
                alibi.as_ptr(),
                scale,
                tanh_scale,
                window_left,
                window_right,
                seqlen_q,
                seqlen_k,
                has_alibi,
                alibi_causal,
                h,
                gqa,
                hs_u32,
                q_bs,
                q_ss,
                q_hs,
                k_bs,
                k_ss,
                k_hs,
                v_bs,
                v_ss,
                v_hs,
                alibi_bs,
            );
        }
    }

    #[kernel]
    pub unsafe fn flash_attn_fwd_d96(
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
        h: u32,
        gqa: u32,
        hs_u32: u32,
        q_bs: u32,
        q_ss: u32,
        q_hs: u32,
        k_bs: u32,
        k_ss: u32,
        k_hs: u32,
        v_bs: u32,
        v_ss: u32,
        v_hs: u32,
        alibi_bs: u32,
    ) {
        unsafe {
            flash_attn_core_d96::<false>(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                o.as_mut_ptr(),
                lse.as_mut_ptr(),
                alibi.as_ptr(),
                scale,
                tanh_scale,
                window_left,
                window_right,
                seqlen_q,
                seqlen_k,
                has_alibi,
                alibi_causal,
                h,
                gqa,
                hs_u32,
                q_bs,
                q_ss,
                q_hs,
                k_bs,
                k_ss,
                k_hs,
                v_bs,
                v_ss,
                v_hs,
                alibi_bs,
            );
        }
    }

    #[kernel]
    pub unsafe fn flash_attn_fwd_d96_bf16(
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
        h: u32,
        gqa: u32,
        hs_u32: u32,
        q_bs: u32,
        q_ss: u32,
        q_hs: u32,
        k_bs: u32,
        k_ss: u32,
        k_hs: u32,
        v_bs: u32,
        v_ss: u32,
        v_hs: u32,
        alibi_bs: u32,
    ) {
        unsafe {
            flash_attn_core_d96::<true>(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                o.as_mut_ptr(),
                lse.as_mut_ptr(),
                alibi.as_ptr(),
                scale,
                tanh_scale,
                window_left,
                window_right,
                seqlen_q,
                seqlen_k,
                has_alibi,
                alibi_causal,
                h,
                gqa,
                hs_u32,
                q_bs,
                q_ss,
                q_hs,
                k_bs,
                k_ss,
                k_hs,
                v_bs,
                v_ss,
                v_hs,
                alibi_bs,
            );
        }
    }

    #[kernel]
    pub unsafe fn flash_attn_fwd_d128(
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
        h: u32,
        gqa: u32,
        hs_u32: u32,
        q_bs: u32,
        q_ss: u32,
        q_hs: u32,
        k_bs: u32,
        k_ss: u32,
        k_hs: u32,
        v_bs: u32,
        v_ss: u32,
        v_hs: u32,
        alibi_bs: u32,
    ) {
        unsafe {
            flash_attn_core_d128::<false>(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                o.as_mut_ptr(),
                lse.as_mut_ptr(),
                alibi.as_ptr(),
                scale,
                tanh_scale,
                window_left,
                window_right,
                seqlen_q,
                seqlen_k,
                has_alibi,
                alibi_causal,
                h,
                gqa,
                hs_u32,
                q_bs,
                q_ss,
                q_hs,
                k_bs,
                k_ss,
                k_hs,
                v_bs,
                v_ss,
                v_hs,
                alibi_bs,
            );
        }
    }

    #[kernel]
    pub unsafe fn flash_attn_fwd_d128_bf16(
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
        h: u32,
        gqa: u32,
        hs_u32: u32,
        q_bs: u32,
        q_ss: u32,
        q_hs: u32,
        k_bs: u32,
        k_ss: u32,
        k_hs: u32,
        v_bs: u32,
        v_ss: u32,
        v_hs: u32,
        alibi_bs: u32,
    ) {
        unsafe {
            flash_attn_core_d128::<true>(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                o.as_mut_ptr(),
                lse.as_mut_ptr(),
                alibi.as_ptr(),
                scale,
                tanh_scale,
                window_left,
                window_right,
                seqlen_q,
                seqlen_k,
                has_alibi,
                alibi_causal,
                h,
                gqa,
                hs_u32,
                q_bs,
                q_ss,
                q_hs,
                k_bs,
                k_ss,
                k_hs,
                v_bs,
                v_ss,
                v_hs,
                alibi_bs,
            );
        }
    }

    #[kernel]
    pub unsafe fn flash_attn_fwd_d96_k32(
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
        h: u32,
        gqa: u32,
        hs_u32: u32,
        q_bs: u32,
        q_ss: u32,
        q_hs: u32,
        k_bs: u32,
        k_ss: u32,
        k_hs: u32,
        v_bs: u32,
        v_ss: u32,
        v_hs: u32,
        alibi_bs: u32,
    ) {
        unsafe {
            flash_attn_core_d96_k32::<false>(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                o.as_mut_ptr(),
                lse.as_mut_ptr(),
                alibi.as_ptr(),
                scale,
                tanh_scale,
                window_left,
                window_right,
                seqlen_q,
                seqlen_k,
                has_alibi,
                alibi_causal,
                h,
                gqa,
                hs_u32,
                q_bs,
                q_ss,
                q_hs,
                k_bs,
                k_ss,
                k_hs,
                v_bs,
                v_ss,
                v_hs,
                alibi_bs,
            );
        }
    }

    #[kernel]
    pub unsafe fn flash_attn_fwd_d96_k32_bf16(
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
        h: u32,
        gqa: u32,
        hs_u32: u32,
        q_bs: u32,
        q_ss: u32,
        q_hs: u32,
        k_bs: u32,
        k_ss: u32,
        k_hs: u32,
        v_bs: u32,
        v_ss: u32,
        v_hs: u32,
        alibi_bs: u32,
    ) {
        unsafe {
            flash_attn_core_d96_k32::<true>(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                o.as_mut_ptr(),
                lse.as_mut_ptr(),
                alibi.as_ptr(),
                scale,
                tanh_scale,
                window_left,
                window_right,
                seqlen_q,
                seqlen_k,
                has_alibi,
                alibi_causal,
                h,
                gqa,
                hs_u32,
                q_bs,
                q_ss,
                q_hs,
                k_bs,
                k_ss,
                k_hs,
                v_bs,
                v_ss,
                v_hs,
                alibi_bs,
            );
        }
    }

    #[kernel]
    pub unsafe fn flash_attn_fwd_d128_k32(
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
        h: u32,
        gqa: u32,
        hs_u32: u32,
        q_bs: u32,
        q_ss: u32,
        q_hs: u32,
        k_bs: u32,
        k_ss: u32,
        k_hs: u32,
        v_bs: u32,
        v_ss: u32,
        v_hs: u32,
        alibi_bs: u32,
    ) {
        unsafe {
            flash_attn_core_d128_k32::<false>(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                o.as_mut_ptr(),
                lse.as_mut_ptr(),
                alibi.as_ptr(),
                scale,
                tanh_scale,
                window_left,
                window_right,
                seqlen_q,
                seqlen_k,
                has_alibi,
                alibi_causal,
                h,
                gqa,
                hs_u32,
                q_bs,
                q_ss,
                q_hs,
                k_bs,
                k_ss,
                k_hs,
                v_bs,
                v_ss,
                v_hs,
                alibi_bs,
            );
        }
    }

    #[kernel]
    pub unsafe fn flash_attn_fwd_d128_k32_bf16(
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
        h: u32,
        gqa: u32,
        hs_u32: u32,
        q_bs: u32,
        q_ss: u32,
        q_hs: u32,
        k_bs: u32,
        k_ss: u32,
        k_hs: u32,
        v_bs: u32,
        v_ss: u32,
        v_hs: u32,
        alibi_bs: u32,
    ) {
        unsafe {
            flash_attn_core_d128_k32::<true>(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                o.as_mut_ptr(),
                lse.as_mut_ptr(),
                alibi.as_ptr(),
                scale,
                tanh_scale,
                window_left,
                window_right,
                seqlen_q,
                seqlen_k,
                has_alibi,
                alibi_causal,
                h,
                gqa,
                hs_u32,
                q_bs,
                q_ss,
                q_hs,
                k_bs,
                k_ss,
                k_hs,
                v_bs,
                v_ss,
                v_hs,
                alibi_bs,
            );
        }
    }

    #[kernel]
    pub unsafe fn flash_attn_fwd_d192(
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
        h: u32,
        gqa: u32,
        hs_u32: u32,
        q_bs: u32,
        q_ss: u32,
        q_hs: u32,
        k_bs: u32,
        k_ss: u32,
        k_hs: u32,
        v_bs: u32,
        v_ss: u32,
        v_hs: u32,
        alibi_bs: u32,
    ) {
        unsafe {
            flash_attn_core_d192::<false>(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                o.as_mut_ptr(),
                lse.as_mut_ptr(),
                alibi.as_ptr(),
                scale,
                tanh_scale,
                window_left,
                window_right,
                seqlen_q,
                seqlen_k,
                has_alibi,
                alibi_causal,
                h,
                gqa,
                hs_u32,
                q_bs,
                q_ss,
                q_hs,
                k_bs,
                k_ss,
                k_hs,
                v_bs,
                v_ss,
                v_hs,
                alibi_bs,
            );
        }
    }

    #[kernel]
    pub unsafe fn flash_attn_fwd_d192_bf16(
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
        h: u32,
        gqa: u32,
        hs_u32: u32,
        q_bs: u32,
        q_ss: u32,
        q_hs: u32,
        k_bs: u32,
        k_ss: u32,
        k_hs: u32,
        v_bs: u32,
        v_ss: u32,
        v_hs: u32,
        alibi_bs: u32,
    ) {
        unsafe {
            flash_attn_core_d192::<true>(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                o.as_mut_ptr(),
                lse.as_mut_ptr(),
                alibi.as_ptr(),
                scale,
                tanh_scale,
                window_left,
                window_right,
                seqlen_q,
                seqlen_k,
                has_alibi,
                alibi_causal,
                h,
                gqa,
                hs_u32,
                q_bs,
                q_ss,
                q_hs,
                k_bs,
                k_ss,
                k_hs,
                v_bs,
                v_ss,
                v_hs,
                alibi_bs,
            );
        }
    }

    #[kernel]
    pub unsafe fn flash_attn_fwd_d192_k32(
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
        h: u32,
        gqa: u32,
        hs_u32: u32,
        q_bs: u32,
        q_ss: u32,
        q_hs: u32,
        k_bs: u32,
        k_ss: u32,
        k_hs: u32,
        v_bs: u32,
        v_ss: u32,
        v_hs: u32,
        alibi_bs: u32,
    ) {
        unsafe {
            flash_attn_core_d192_k32::<false>(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                o.as_mut_ptr(),
                lse.as_mut_ptr(),
                alibi.as_ptr(),
                scale,
                tanh_scale,
                window_left,
                window_right,
                seqlen_q,
                seqlen_k,
                has_alibi,
                alibi_causal,
                h,
                gqa,
                hs_u32,
                q_bs,
                q_ss,
                q_hs,
                k_bs,
                k_ss,
                k_hs,
                v_bs,
                v_ss,
                v_hs,
                alibi_bs,
            );
        }
    }

    #[kernel]
    pub unsafe fn flash_attn_fwd_d192_k32_bf16(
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
        h: u32,
        gqa: u32,
        hs_u32: u32,
        q_bs: u32,
        q_ss: u32,
        q_hs: u32,
        k_bs: u32,
        k_ss: u32,
        k_hs: u32,
        v_bs: u32,
        v_ss: u32,
        v_hs: u32,
        alibi_bs: u32,
    ) {
        unsafe {
            flash_attn_core_d192_k32::<true>(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                o.as_mut_ptr(),
                lse.as_mut_ptr(),
                alibi.as_ptr(),
                scale,
                tanh_scale,
                window_left,
                window_right,
                seqlen_q,
                seqlen_k,
                has_alibi,
                alibi_causal,
                h,
                gqa,
                hs_u32,
                q_bs,
                q_ss,
                q_hs,
                k_bs,
                k_ss,
                k_hs,
                v_bs,
                v_ss,
                v_hs,
                alibi_bs,
            );
        }
    }

    #[kernel]
    pub unsafe fn flash_attn_fwd_d256_k32(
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
        h: u32,
        gqa: u32,
        hs_u32: u32,
        q_bs: u32,
        q_ss: u32,
        q_hs: u32,
        k_bs: u32,
        k_ss: u32,
        k_hs: u32,
        v_bs: u32,
        v_ss: u32,
        v_hs: u32,
        alibi_bs: u32,
    ) {
        unsafe {
            flash_attn_core_d256_k32::<false>(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                o.as_mut_ptr(),
                lse.as_mut_ptr(),
                alibi.as_ptr(),
                scale,
                tanh_scale,
                window_left,
                window_right,
                seqlen_q,
                seqlen_k,
                has_alibi,
                alibi_causal,
                h,
                gqa,
                hs_u32,
                q_bs,
                q_ss,
                q_hs,
                k_bs,
                k_ss,
                k_hs,
                v_bs,
                v_ss,
                v_hs,
                alibi_bs,
            );
        }
    }

    #[kernel]
    pub unsafe fn flash_attn_fwd_d256_k32_bf16(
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
        h: u32,
        gqa: u32,
        hs_u32: u32,
        q_bs: u32,
        q_ss: u32,
        q_hs: u32,
        k_bs: u32,
        k_ss: u32,
        k_hs: u32,
        v_bs: u32,
        v_ss: u32,
        v_hs: u32,
        alibi_bs: u32,
    ) {
        unsafe {
            flash_attn_core_d256_k32::<true>(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                o.as_mut_ptr(),
                lse.as_mut_ptr(),
                alibi.as_ptr(),
                scale,
                tanh_scale,
                window_left,
                window_right,
                seqlen_q,
                seqlen_k,
                has_alibi,
                alibi_causal,
                h,
                gqa,
                hs_u32,
                q_bs,
                q_ss,
                q_hs,
                k_bs,
                k_ss,
                k_hs,
                v_bs,
                v_ss,
                v_hs,
                alibi_bs,
            );
        }
    }

    #[kernel]
    pub unsafe fn flash_attn_fwd_d256(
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
        h: u32,
        gqa: u32,
        hs_u32: u32,
        q_bs: u32,
        q_ss: u32,
        q_hs: u32,
        k_bs: u32,
        k_ss: u32,
        k_hs: u32,
        v_bs: u32,
        v_ss: u32,
        v_hs: u32,
        alibi_bs: u32,
    ) {
        unsafe {
            flash_attn_core_d256::<false>(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                o.as_mut_ptr(),
                lse.as_mut_ptr(),
                alibi.as_ptr(),
                scale,
                tanh_scale,
                window_left,
                window_right,
                seqlen_q,
                seqlen_k,
                has_alibi,
                alibi_causal,
                h,
                gqa,
                hs_u32,
                q_bs,
                q_ss,
                q_hs,
                k_bs,
                k_ss,
                k_hs,
                v_bs,
                v_ss,
                v_hs,
                alibi_bs,
            );
        }
    }

    #[kernel]
    pub unsafe fn flash_attn_fwd_d256_bf16(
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
        h: u32,
        gqa: u32,
        hs_u32: u32,
        q_bs: u32,
        q_ss: u32,
        q_hs: u32,
        k_bs: u32,
        k_ss: u32,
        k_hs: u32,
        v_bs: u32,
        v_ss: u32,
        v_hs: u32,
        alibi_bs: u32,
    ) {
        unsafe {
            flash_attn_core_d256::<true>(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                o.as_mut_ptr(),
                lse.as_mut_ptr(),
                alibi.as_ptr(),
                scale,
                tanh_scale,
                window_left,
                window_right,
                seqlen_q,
                seqlen_k,
                has_alibi,
                alibi_causal,
                h,
                gqa,
                hs_u32,
                q_bs,
                q_ss,
                q_hs,
                k_bs,
                k_ss,
                k_hs,
                v_bs,
                v_ss,
                v_hs,
                alibi_bs,
            );
        }
    }
}

fn main() {}
