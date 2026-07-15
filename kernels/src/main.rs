#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use cuda_device::async_copy::cp_async_ca_zfill_16;
use cuda_device::convert::cvt_f16x2_f32;
use cuda_device::device;
use cuda_device::shared::DynamicSharedArray;
use cuda_device::warp::shuffle_xor;
use cuda_device::wmma::{
    ldmatrix_x2, ldmatrix_x2_trans, ldmatrix_x4, mma_m16n8k16_f32_bf16, mma_m16n8k16_f32_f16,
};
use cuda_device::{DisjointSlice, kernel, ptx_asm, thread, warp};

const LOG2_E: f32 = 1.442_695_04;

const LN_2: f32 = 0.693_147_18;

const SMEM_PAD_U32: usize = 4;

const SMEM_BUDGET: usize = 101_376;

#[device]
pub fn fast_exp2(x: f32) -> f32 {
    let y: f32;
    unsafe {
        ptx_asm!("ex2.approx.f32 %0, %1;", out("=f") y, in("f") x, options(register_only));
    }
    y
}

#[device]
pub fn fmax(a: f32, b: f32) -> f32 {
    let out: f32;
    unsafe {
        ptx_asm!("max.f32 %0, %1, %2;", out("=f") out, in("f") a, in("f") b);
    }
    out
}

#[device]
pub fn tanh_approx(x: f32) -> f32 {
    let out: f32;
    unsafe {
        ptx_asm!("tanh.approx.f32 %0, %1;", out("=f") out, in("f") x);
    }
    out
}

#[device]
pub fn lg2_approx(x: f32) -> f32 {
    let l2: f32;
    unsafe {
        ptx_asm!("lg2.approx.f32 %0, %1;", out("=f") l2, in("f") x);
    }
    l2
}

#[device]
pub fn fabs(x: f32) -> f32 {
    let out: f32;
    unsafe {
        ptx_asm!("abs.f32 %0, %1;", out("=f") out, in("f") x);
    }
    out
}

#[device]
pub fn cvt_bf16x2_f32(lo: f32, hi: f32) -> u32 {
    let out: u32;
    unsafe {
        ptx_asm!("cvt.rn.bf16x2.f32 %0, %2, %1;", out("=r") out, in("f") lo, in("f") hi);
    }
    out
}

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

#[device]
pub fn cvt<const BF16: bool>(lo: f32, hi: f32) -> u32 {
    if BF16 {
        cvt_bf16x2_f32(lo, hi)
    } else {
        cvt_f16x2_f32(lo, hi)
    }
}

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
                const BLOCK_ROWS: u32 = $rows;
                const KEYS: u32 = $keys;
                const RFRAGS: usize = $rfrags;
                const THREADS: u32 = $rows * 2 / $rfrags;
                const NKT: usize = $keys / 8;
                const PV_CHUNKS: usize = $keys / 16;
                let d_u32 = $hd / 2;
                let smem_stride = d_u32 + SMEM_PAD_U32;
                let tile_bytes = KEYS as usize * smem_stride * 4;

                let double = 4 * tile_bytes <= SMEM_BUDGET;

                let vbuf0_off = if double { 2 * tile_bytes } else { tile_bytes };
                let kbuf0 = DynamicSharedArray::<u32, 16>::get();
                let vbuf0 = DynamicSharedArray::<u32, 16>::offset(vbuf0_off);
                let kbuf1 = DynamicSharedArray::<u32, 16>::offset(tile_bytes);
                let vbuf1 = DynamicSharedArray::<u32, 16>::offset(3 * tile_bytes);

                let tid = thread::threadIdx_x();
                let warp_id = warp::warp_id();
                let lane_id = tid % 32;
                let q_block = thread::blockIdx_x();
                let bh = thread::blockIdx_y();

                let group = lane_id >> 2;
                let pair = lane_id & 3;

                let q_row_base = q_block * BLOCK_ROWS;
                let warp_row = warp_id * 16 * RFRAGS as u32;

                let b = bh / h;
                let head = bh % h;
                let kv_head = head / gqa;
                let q_base = b as usize * q_bs as usize + head as usize * q_hs as usize;
                let k_base = b as usize * k_bs as usize + kv_head as usize * k_hs as usize;
                let v_base = b as usize * v_bs as usize + kv_head as usize * v_hs as usize;
                let o_ss = h as usize * hs_u32 as usize;
                let o_base =
                    b as usize * seqlen_q as usize * o_ss + head as usize * hs_u32 as usize;
                let off = seqlen_k as i32 - seqlen_q as i32;
                let slope = if has_alibi != 0 {
                    *alibi.add(b as usize * alibi_bs as usize + head as usize)
                } else {
                    0.0
                };

                let scale = scale * LOG2_E;
                let slope = slope * LOG2_E;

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

                let kv_limit = if window_right >= 0 {
                    let last_row = (q_row_base + BLOCK_ROWS - 1).min(seqlen_q - 1) as i32;
                    (last_row + 1 + off + window_right).clamp(0, seqlen_k as i32) as u32
                } else {
                    seqlen_k
                };
                let num_tiles = kv_limit.div_ceil(KEYS);

                let kv_start_tile = if window_left >= 0 {
                    let first =
                        (q_row_base as i32 + off - window_left).clamp(0, seqlen_k as i32) as u32;
                    first / KEYS
                } else {
                    0
                };

                macro_rules! stage_tile {
                    ($smem:expr, $src:expr, $base:expr, $gbase:expr, $sstride:expr) => {{
                        let smem = $smem;
                        let src_ptr = $src;
                        let mut i = tid as usize * 4;
                        while i < KEYS as usize * d_u32 {
                            let row = i / d_u32;
                            let col = i % d_u32;
                            let krow = $base as usize + row;
                            let row_ok = krow < seqlen_k as usize;
                            let col_ok = col < hs_u32 as usize;
                            let src_row = if row_ok { krow } else { seqlen_k as usize - 1 };
                            let src_col = if col_ok { col } else { 0 };
                            let g = $gbase + src_row * $sstride as usize + src_col;
                            let sz: u32 = if row_ok && col_ok { 16 } else { 0 };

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
                        stage_tile!(kbuf0, k, kv_base, k_base, k_ss);
                        stage_tile!(vbuf0, v, kv_base, v_base, v_ss);
                        ptx_asm!("cp.async.commit_group;", clobber("memory"));
                        ptx_asm!("cp.async.wait_group 0;", clobber("memory"));
                        thread::sync_threads();
                        (kbuf0 as *const u32, vbuf0 as *const u32)
                    };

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

def_flash_core!(flash_attn_core_d32, 32, 2, 4, 64, 64, 1);
def_flash_core!(flash_attn_core_d64, 64, 4, 8, 64, 64, 1);
def_flash_core!(flash_attn_core_d96, 96, 6, 12, 128, 64, 1);
def_flash_core!(flash_attn_core_d128, 128, 8, 16, 128, 64, 1);
def_flash_core!(flash_attn_core_d192, 192, 12, 24, 128, 64, 1);
def_flash_core!(flash_attn_core_d256, 256, 16, 32, 128, 64, 1);
def_flash_core!(flash_attn_core_d96_k32, 96, 6, 12, 128, 32, 2);
def_flash_core!(flash_attn_core_d128_k32, 128, 8, 16, 128, 32, 2);

def_flash_core!(flash_attn_core_d192_k32, 192, 12, 24, 128, 32, 1);
def_flash_core!(flash_attn_core_d256_k32, 256, 16, 32, 128, 32, 1);

pub trait FlashSpec {
    unsafe fn run(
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
    );
}

macro_rules! def_flash_spec {
    ($name:ident, $core:ident, $bf16:literal) => {
        #[allow(non_camel_case_types)]
        pub struct $name;

        impl FlashSpec for $name {
            unsafe fn run(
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
                    $core::<$bf16>(
                        q,
                        k,
                        v,
                        o,
                        lse,
                        alibi,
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
    };
}

def_flash_spec!(d32, flash_attn_core_d32, false);
def_flash_spec!(d32_bf16, flash_attn_core_d32, true);
def_flash_spec!(d64, flash_attn_core_d64, false);
def_flash_spec!(d64_bf16, flash_attn_core_d64, true);
def_flash_spec!(d96, flash_attn_core_d96, false);
def_flash_spec!(d96_bf16, flash_attn_core_d96, true);
def_flash_spec!(d128, flash_attn_core_d128, false);
def_flash_spec!(d128_bf16, flash_attn_core_d128, true);
def_flash_spec!(d192, flash_attn_core_d192, false);
def_flash_spec!(d192_bf16, flash_attn_core_d192, true);
def_flash_spec!(d256, flash_attn_core_d256, false);
def_flash_spec!(d256_bf16, flash_attn_core_d256, true);
def_flash_spec!(d96_k32, flash_attn_core_d96_k32, false);
def_flash_spec!(d96_k32_bf16, flash_attn_core_d96_k32, true);
def_flash_spec!(d128_k32, flash_attn_core_d128_k32, false);
def_flash_spec!(d128_k32_bf16, flash_attn_core_d128_k32, true);
def_flash_spec!(d192_k32, flash_attn_core_d192_k32, false);
def_flash_spec!(d192_k32_bf16, flash_attn_core_d192_k32, true);
def_flash_spec!(d256_k32, flash_attn_core_d256_k32, false);
def_flash_spec!(d256_k32_bf16, flash_attn_core_d256_k32, true);

#[kernel(
    d32,
    d32_bf16,
    d64,
    d64_bf16,
    d96,
    d96_bf16,
    d128,
    d128_bf16,
    d192,
    d192_bf16,
    d256,
    d256_bf16,
    d96_k32,
    d96_k32_bf16,
    d128_k32,
    d128_k32_bf16,
    d192_k32,
    d192_k32_bf16,
    d256_k32,
    d256_k32_bf16
)]
pub fn flash_attn_fwd<S: FlashSpec>(
    q: &[u32],
    k: &[u32],
    v: &[u32],
    o: DisjointSlice<u32>,
    lse: DisjointSlice<f32>,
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
    let mut o = o;
    let mut lse = lse;
    unsafe {
        S::run(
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

fn main() {}
