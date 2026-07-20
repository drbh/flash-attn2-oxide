// Forward-kernel building blocks: staging, QK/PV math, scoring, softmax, and output writes.

use crate::config::{FwdConfig, KvRange, LaunchTile, TensorBases};
use crate::inlined::{cvt, fabs, fast_exp2, fmax, lg2_approx, mma, tanh_approx};
use cuda_device::async_copy::cp_async_ca_zfill_16;
use cuda_device::device;
use cuda_device::ptx_asm;
use cuda_device::shared::DynamicSharedArray;
use cuda_device::thread;
use cuda_device::warp::shuffle_xor_f32;
use cuda_device::wmma::{ldmatrix_x2, ldmatrix_x2_trans, ldmatrix_x4};

pub const LOG2_E: f32 = 1.442_695_04;

const LN_2: f32 = 0.693_147_18;

const SMEM_PAD_U32: usize = 4;

const SMEM_BUDGET: usize = 101_376;

// Stage 0: describes the shared-memory tile shape used by Q, K, and V staging.
#[derive(Clone, Copy)]
pub struct SmemLayout {
    pub d_u32: usize,
    pub stride: usize,
    tile_bytes: usize,
    pub double: bool,
}

impl SmemLayout {
    pub fn new<const HD: usize, const KEYS: u32>() -> Self {
        let d_u32 = HD / 2;
        let stride = d_u32 + SMEM_PAD_U32;
        let tile_bytes = KEYS as usize * stride * 4;
        Self {
            d_u32,
            stride,
            tile_bytes,
            double: 4 * tile_bytes <= SMEM_BUDGET,
        }
    }
}

// Stage 0: owns the dynamic shared-memory buffers used for single or double buffering.
#[derive(Clone, Copy)]
pub struct SmemBuffers {
    pub k0: *mut u32,
    pub v0: *mut u32,
    pub k1: *mut u32,
    pub v1: *mut u32,
}

impl SmemBuffers {
    pub unsafe fn new(layout: SmemLayout) -> Self {
        let v0_off = if layout.double {
            2 * layout.tile_bytes
        } else {
            layout.tile_bytes
        };
        Self {
            k0: DynamicSharedArray::<u32, 16>::get(),
            v0: DynamicSharedArray::<u32, 16>::offset(v0_off),
            k1: DynamicSharedArray::<u32, 16>::offset(layout.tile_bytes),
            v1: DynamicSharedArray::<u32, 16>::offset(3 * layout.tile_bytes),
        }
    }
}

// Stage 1: stage Q through shared memory and return its resident MMA fragments.
#[device]
pub unsafe fn load_q_frag<
    const FRAGS: usize,
    const RFRAGS: usize,
    const NFQ: usize,
    const BLOCK_ROWS: u32,
    const THREADS: u32,
>(
    q: *const u32,
    scratch: *mut u32,
    cfg: &FwdConfig,
    tile: &LaunchTile,
    bases: &TensorBases,
    layout: SmemLayout,
) -> [[u32; 4]; FRAGS] {
    unsafe {
        let mut i = tile.tid as usize;
        while i < BLOCK_ROWS as usize * layout.d_u32 {
            let row = i / layout.d_u32;
            let col = i % layout.d_u32;
            let qrow = tile.q_row_base as usize + row;
            let val = if qrow < cfg.seqlen_q as usize && col < cfg.hs_u32 as usize {
                *q.add(bases.q + qrow * cfg.q.seq as usize + col)
            } else {
                0
            };
            *scratch.add(row * layout.stride + col) = val;
            i += THREADS as usize;
        }
        thread::sync_threads();

        let a_row = tile.warp_row + (tile.lane_id & 7) + ((tile.lane_id >> 3) & 1) * 8;
        let a_col_half = ((tile.lane_id >> 4) as usize) * 4;
        let base = scratch as *const u32;
        let mut f = [[0u32; 4]; FRAGS];
        let mut rf = 0usize;
        #[unroll]
        while rf < RFRAGS {
            let row = a_row as usize + rf * 16;
            let mut kc = 0usize;
            #[unroll]
            while kc < NFQ {
                f[rf * NFQ + kc] = ldmatrix_x4(base.add(row * layout.stride + kc * 8 + a_col_half));
                kc += 1;
            }
            rf += 1;
        }
        thread::sync_threads();
        f
    }
}

// Stage 3/4 helper: copy one global tile into shared memory with boundary zero-fill.
#[device]
unsafe fn stage_tile<const KEYS: u32, const THREADS: u32>(
    smem: *mut u32,
    src: *const u32,
    base: u32,
    gbase: usize,
    seq_stride: u32,
    cfg: &FwdConfig,
    tile: &LaunchTile,
    layout: SmemLayout,
) {
    unsafe {
        let mut i = tile.tid as usize * 4;
        while i < KEYS as usize * layout.d_u32 {
            let row = i / layout.d_u32;
            let col = i % layout.d_u32;
            let krow = base as usize + row;
            let row_ok = krow < cfg.seqlen_k as usize;
            let col_ok = col < cfg.hs_u32 as usize;
            let src_row = if row_ok {
                krow
            } else {
                cfg.seqlen_k as usize - 1
            };
            let src_col = if col_ok { col } else { 0 };
            let g = gbase + src_row * seq_stride as usize + src_col;
            let sz: u32 = if row_ok && col_ok { 16 } else { 0 };
            cp_async_ca_zfill_16(
                smem.add(row * layout.stride + col),
                src.add(g) as *const u8,
                sz,
            );
            i += THREADS as usize * 4;
        }
    }
}

// Stage 3/4 helper: stage matching K and V tiles into their shared-memory buffers.
#[device]
unsafe fn stage_kv_pair<const KEYS: u32, const THREADS: u32>(
    k_smem: *mut u32,
    v_smem: *mut u32,
    k: *const u32,
    v: *const u32,
    base: u32,
    cfg: &FwdConfig,
    tile: &LaunchTile,
    bases: &TensorBases,
    layout: SmemLayout,
) {
    unsafe {
        stage_tile::<KEYS, THREADS>(k_smem, k, base, bases.k, cfg.k.seq, cfg, tile, layout);
        stage_tile::<KEYS, THREADS>(v_smem, v, base, bases.v, cfg.v.seq, cfg, tile, layout);
    }
}

// Stage 3: prefetch the first K/V tile when the kernel can double buffer.
#[device]
pub unsafe fn prefetch_first_kv<const KEYS: u32, const THREADS: u32>(
    k: *const u32,
    v: *const u32,
    cfg: &FwdConfig,
    tile: &LaunchTile,
    bases: &TensorBases,
    range: KvRange,
    smem: SmemBuffers,
    layout: SmemLayout,
) {
    unsafe {
        if layout.double && range.start_tile < range.num_tiles {
            stage_kv_pair::<KEYS, THREADS>(
                smem.k0,
                smem.v0,
                k,
                v,
                range.start_tile * KEYS,
                cfg,
                tile,
                bases,
                layout,
            );
            ptx_asm!("cp.async.commit_group;", clobber("memory"));
        }
    }
}

// Stage 4: expose the current staged K/V tile and enqueue the next tile if possible.
#[device]
pub unsafe fn stage_kv_tile<const KEYS: u32, const THREADS: u32>(
    k: *const u32,
    v: *const u32,
    cfg: &FwdConfig,
    tile: &LaunchTile,
    bases: &TensorBases,
    range: KvRange,
    smem: SmemBuffers,
    layout: SmemLayout,
    j: u32,
) -> (*const u32, *const u32) {
    unsafe {
        let kv_base = j * KEYS;
        if layout.double {
            let odd = ((j - range.start_tile) & 1) == 1;
            if j + 1 < range.num_tiles {
                let next_base = (j + 1) * KEYS;
                let nxt_k = if odd { smem.k0 } else { smem.k1 };
                let nxt_v = if odd { smem.v0 } else { smem.v1 };
                stage_kv_pair::<KEYS, THREADS>(
                    nxt_k, nxt_v, k, v, next_base, cfg, tile, bases, layout,
                );
                ptx_asm!("cp.async.commit_group;", clobber("memory"));
                ptx_asm!("cp.async.wait_group 1;", clobber("memory"));
            } else {
                ptx_asm!("cp.async.wait_group 0;", clobber("memory"));
            }
            thread::sync_threads();
            let kb = if odd { smem.k1 } else { smem.k0 };
            let vb = if odd { smem.v1 } else { smem.v0 };
            (kb as *const u32, vb as *const u32)
        } else {
            stage_kv_pair::<KEYS, THREADS>(
                smem.k0, smem.v0, k, v, kv_base, cfg, tile, bases, layout,
            );
            ptx_asm!("cp.async.commit_group;", clobber("memory"));
            ptx_asm!("cp.async.wait_group 0;", clobber("memory"));
            thread::sync_threads();
            (smem.k0 as *const u32, smem.v0 as *const u32)
        }
    }
}

// Stage 5: multiply Q fragments by the staged K tile to produce raw score fragments.
#[device]
pub unsafe fn compute_qk<
    const BF16: bool,
    const RFRAGS: usize,
    const NFQ: usize,
    const NKT: usize,
>(
    s: &mut [[f32; 4]],
    q_frag: &[[u32; 4]],
    k_smem_base: *const u32,
    tile: &LaunchTile,
    layout: SmemLayout,
) {
    unsafe {
        let mut kc = 0usize;
        #[unroll]
        while kc < NFQ {
            let mut nt = 0usize;
            #[unroll]
            while nt < NKT {
                let l16 = (tile.lane_id & 15) as usize;
                let b_row = nt * 8 + (l16 & 7);
                let b_col_u32 = kc * 8 + (l16 >> 3) * 4;
                let b = ldmatrix_x2(k_smem_base.add(b_row * layout.stride + b_col_u32));
                let mut rf = 0usize;
                #[unroll]
                while rf < RFRAGS {
                    s[rf * NKT + nt] = mma::<BF16>(s[rf * NKT + nt], q_frag[rf * NFQ + kc], b);
                    rf += 1;
                }
                nt += 1;
            }
            kc += 1;
        }
    }
}

// Stage 5: bundles the runtime scoring knobs used by scale, masking, softcap, and ALiBi.
#[derive(Clone, Copy)]
struct ScoreArgs {
    off: i32,
    key_len: i32,
    scale: f32,
    tanh_scale: f32,
    slope: f32,
    has_alibi: u32,
    alibi_causal: u32,
    window_left: i32,
    window_right: i32,
}

// Stage 5 helper: apply scale, optional softcap, and optional ALiBi without masking.
#[device]
fn score_base(args: ScoreArgs, raw: f32, row: i32, col: i32) -> f32 {
    let x = if args.tanh_scale > 0.0 {
        tanh_approx(raw * args.tanh_scale)
    } else {
        raw
    };
    let mut s = x * args.scale;
    if args.has_alibi != 0 {
        if args.alibi_causal != 0 {
            s += args.slope * (col as f32);
        } else {
            s -= args.slope * fabs((row + args.off - col) as f32);
        }
    }
    s
}

// Stage 5 helper: extend base scoring with padding, causal, and local-window masks.
#[device]
fn score_masked(args: ScoreArgs, raw: f32, row: i32, col: i32) -> f32 {
    let mut s = score_base(args, raw, row, col);
    let mask_pad = col >= args.key_len;
    let mask_right = args.window_right >= 0 && col >= row + 1 + args.off + args.window_right;
    let mask_left = args.window_left >= 0 && col < row + args.off - args.window_left;
    if mask_pad || mask_right || mask_left {
        s = -1.0e30;
    }
    s
}

// Stage 5 helper: statically select the masked or unmasked score path for one element.
#[device]
fn score_elem<const MASK: bool>(args: ScoreArgs, raw: f32, row: i32, col: i32) -> f32 {
    if MASK {
        score_masked(args, raw, row, col)
    } else {
        score_base(args, raw, row, col)
    }
}

// Stage 5 helper: score the four MMA lanes held by one fragment.
#[device]
fn score_frag<const MASK: bool>(f: &mut [f32; 4], row0: i32, row1: i32, col: i32, args: ScoreArgs) {
    f[0] = score_elem::<MASK>(args, f[0], row0, col);
    f[1] = score_elem::<MASK>(args, f[1], row0, col + 1);
    f[2] = score_elem::<MASK>(args, f[2], row1, col);
    f[3] = score_elem::<MASK>(args, f[3], row1, col + 1);
}

// Stage 5: apply scale, softcap, ALiBi, and any needed masks to the QK score tile.
#[device]
pub fn apply_scores<
    const RFRAGS: usize,
    const NKT: usize,
    const BLOCK_ROWS: u32,
    const KEYS: u32,
>(
    s: &mut [[f32; 4]],
    cfg: &FwdConfig,
    tile: &LaunchTile,
    kv_base: u32,
    off: i32,
    scale: f32,
    tanh_scale: f32,
    slope: f32,
) {
    let warp_row_g = (tile.q_row_base + tile.warp_row + tile.group) as i32;
    let args = ScoreArgs {
        off,
        key_len: cfg.seqlen_k as i32,
        scale,
        tanh_scale,
        slope,
        has_alibi: cfg.has_alibi,
        alibi_causal: cfg.alibi_causal,
        window_left: cfg.window_left,
        window_right: cfg.window_right,
    };
    let needs_mask = kv_base + KEYS > cfg.seqlen_k
        || (cfg.window_right >= 0
            && (kv_base + KEYS - 1) as i32 >= tile.q_row_base as i32 + 1 + off + cfg.window_right)
        || (cfg.window_left >= 0
            && (kv_base as i32)
                < (tile.q_row_base + BLOCK_ROWS - 1) as i32 + off - cfg.window_left);
    if needs_mask {
        apply_score_tile::<true, RFRAGS, NKT>(s, tile, kv_base, warp_row_g, args);
    } else {
        apply_score_tile::<false, RFRAGS, NKT>(s, tile, kv_base, warp_row_g, args);
    }
}

// Stage 5 helper: walk the score tile using the compile-time masked or unmasked path.
#[device]
fn apply_score_tile<const MASK: bool, const RFRAGS: usize, const NKT: usize>(
    s: &mut [[f32; 4]],
    tile: &LaunchTile,
    kv_base: u32,
    warp_row_g: i32,
    args: ScoreArgs,
) {
    let mut rf = 0usize;
    #[unroll]
    while rf < RFRAGS {
        let row_g0 = warp_row_g + (rf as i32) * 16;
        let row_g1 = row_g0 + 8;
        let mut nt = 0usize;
        #[unroll]
        while nt < NKT {
            let col = (kv_base as usize + nt * 8 + tile.pair as usize * 2) as i32;
            score_frag::<MASK>(&mut s[rf * NKT + nt], row_g0, row_g1, col, args);
            nt += 1;
        }
        rf += 1;
    }
}

// Stage 6: update online softmax state and pack probabilities for the next PV MMA.
#[device]
pub fn online_softmax_pack<
    const BF16: bool,
    const RFRAGS: usize,
    const NKT: usize,
    const NFO: usize,
>(
    s: &[[f32; 4]],
    p_pack: &mut [[u32; 2]],
    o_acc: &mut [[f32; 4]],
    m_row: &mut [f32],
    l_row: &mut [f32],
) {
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
        cm0 = fmax(cm0, shuffle_xor_f32(cm0, 1));
        cm0 = fmax(cm0, shuffle_xor_f32(cm0, 2));
        cm1 = fmax(cm1, shuffle_xor_f32(cm1, 1));
        cm1 = fmax(cm1, shuffle_xor_f32(cm1, 2));

        let m_new0 = fmax(m_row[rf * 2], cm0);
        let m_new1 = fmax(m_row[rf * 2 + 1], cm1);
        let alpha0 = fast_exp2(m_row[rf * 2] - m_new0);
        let alpha1 = fast_exp2(m_row[rf * 2 + 1] - m_new1);
        m_row[rf * 2] = m_new0;
        m_row[rf * 2 + 1] = m_new1;

        let guard_rescale = NFO >= 32;
        if !guard_rescale || alpha0 != 1.0 || alpha1 != 1.0 {
            let mut d = 0usize;
            #[unroll]
            while d < NFO {
                let f = &mut o_acc[rf * NFO + d];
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
        cs0 += shuffle_xor_f32(cs0, 1);
        cs0 += shuffle_xor_f32(cs0, 2);
        cs1 += shuffle_xor_f32(cs1, 1);
        cs1 += shuffle_xor_f32(cs1, 2);
        l_row[rf * 2] = l_row[rf * 2] * alpha0 + cs0;
        l_row[rf * 2 + 1] = l_row[rf * 2 + 1] * alpha1 + cs1;
        rf += 1;
    }
}

// Stage 7: multiply packed probabilities by the staged V tile and accumulate output fragments.
#[device]
pub unsafe fn accumulate_values<
    const BF16: bool,
    const RFRAGS: usize,
    const NKT: usize,
    const NFO: usize,
    const PV_CHUNKS: usize,
>(
    o_acc: &mut [[f32; 4]],
    p_pack: &[[u32; 2]],
    v_smem_base: *const u32,
    tile: &LaunchTile,
    layout: SmemLayout,
) {
    unsafe {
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
            while d < NFO {
                let l16 = (tile.lane_id & 15) as usize;
                let b_row = kc * 16 + l16;
                let b_col_u32 = d * 4;
                let b = ldmatrix_x2_trans(v_smem_base.add(b_row * layout.stride + b_col_u32));
                let mut rf = 0usize;
                #[unroll]
                while rf < RFRAGS {
                    o_acc[rf * NFO + d] = mma::<BF16>(o_acc[rf * NFO + d], a[rf], b);
                    rf += 1;
                }
                d += 1;
            }
            kc += 1;
        }
    }
}

// Stage 8: normalize output fragments, then write O and LSE to global memory.
#[device]
pub unsafe fn write_output<const BF16: bool, const RFRAGS: usize, const NFO: usize>(
    o: *mut u32,
    lse: *mut f32,
    o_acc: &[[f32; 4]],
    m_row: &[f32],
    l_row: &[f32],
    cfg: &FwdConfig,
    tile: &LaunchTile,
    bases: &TensorBases,
) {
    unsafe {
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

            let orow0 = (tile.q_row_base + tile.warp_row + tile.group) as usize + rf * 16;
            let orow1 = orow0 + 8;
            let valid0 = orow0 < cfg.seqlen_q as usize;
            let valid1 = orow1 < cfg.seqlen_q as usize;
            let out_row0 = bases.o + orow0 * bases.o_ss;
            let out_row1 = bases.o + orow1 * bases.o_ss;
            let mut d = 0usize;
            #[unroll]
            while d < NFO {
                let f = &o_acc[rf * NFO + d];
                let col = d * 4 + tile.pair as usize;
                if col < cfg.hs_u32 as usize {
                    if valid0 {
                        *o.add(out_row0 + col) = cvt::<BF16>(f[0] * inv_l0, f[1] * inv_l0);
                    }
                    if valid1 {
                        *o.add(out_row1 + col) = cvt::<BF16>(f[2] * inv_l1, f[3] * inv_l1);
                    }
                }
                d += 1;
            }

            if tile.pair == 0 {
                let lse_base = tile.bh as usize * cfg.seqlen_q as usize;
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
