#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

// FlashAttention forward core and top-level device module wiring.

mod config;
mod exports;
mod forward;
mod inlined;

use crate::config::{FwdConfig, KvRange, LaunchTile, TensorBases};
use crate::forward::{
    LOG2_E, SmemBuffers, SmemLayout, accumulate_values, apply_scores, compute_qk, load_q_frag,
    online_softmax_pack, prefetch_first_kv, stage_kv_tile, write_output,
};
use cuda_device::device;
use cuda_device::thread;

#[device]
pub unsafe fn flash_attn_core<
    const BF16: bool,
    const HD: usize,
    const NFQ: usize,
    const NFO: usize,
    const BLOCK_ROWS: u32,
    const KEYS: u32,
    const RFRAGS: usize,
    const THREADS: u32,
    const NKT: usize,
    const PV_CHUNKS: usize,
    const Q_FRAGS: usize,
    const S_FRAGS: usize,
    const O_FRAGS: usize,
    const ROWS: usize,
>(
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
        // Stage 0: derive static shared-memory layout and runtime launch coordinates.
        let layout = SmemLayout::new::<HD, KEYS>();
        let smem = SmemBuffers::new(layout);

        let cfg = FwdConfig::new(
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
        let tile = LaunchTile::new::<BLOCK_ROWS, RFRAGS>(cfg.h, cfg.gqa);
        let bases = TensorBases::new(&cfg, &tile);
        let off = cfg.seqlen_k as i32 - cfg.seqlen_q as i32;
        let slope = if cfg.has_alibi != 0 {
            *alibi.add(tile.b as usize * cfg.alibi_bs as usize + tile.head as usize)
        } else {
            0.0
        };

        let scale = cfg.scale * LOG2_E;
        let tanh_scale = cfg.tanh_scale;
        let slope = slope * LOG2_E;

        // Stage 1: load this CTA's Q tile into shared memory, then into MMA fragments.
        let q_frag = load_q_frag::<Q_FRAGS, RFRAGS, NFQ, BLOCK_ROWS, THREADS>(
            q, smem.k0, &cfg, &tile, &bases, layout,
        );

        // Stage 2: initialize the online softmax/output state for each resident row.
        let mut o_acc = [[0.0f32; 4]; O_FRAGS];
        let mut m_row = [-1.0e30f32; ROWS];
        let mut l_row = [0.0f32; ROWS];

        // Stage 3: choose the K/V tile range and prefetch the first tile when double buffered.
        let kv_range = KvRange::new::<BLOCK_ROWS, KEYS>(&cfg, tile.q_row_base, off);
        prefetch_first_kv::<KEYS, THREADS>(k, v, &cfg, &tile, &bases, kv_range, smem, layout);

        let mut j = kv_range.start_tile;
        while j < kv_range.num_tiles {
            let kv_base = j * KEYS;
            // Stage 4: stage the current K/V tile and schedule the next tile if available.
            let (k_smem_base, v_smem_base) = stage_kv_tile::<KEYS, THREADS>(
                k, v, &cfg, &tile, &bases, kv_range, smem, layout, j,
            );
            let mut s = [[0.0f32; 4]; S_FRAGS];
            // Stage 5: compute QK scores and apply scale, softcap, masks, and ALiBi.
            compute_qk::<BF16, RFRAGS, NFQ, NKT>(&mut s, &q_frag, k_smem_base, &tile, layout);
            apply_scores::<RFRAGS, NKT, BLOCK_ROWS, KEYS>(
                &mut s, &cfg, &tile, kv_base, off, scale, tanh_scale, slope,
            );
            let mut p_pack = [[0u32; 2]; S_FRAGS];
            // Stage 6: update online softmax state and pack probabilities for PV MMA.
            online_softmax_pack::<BF16, RFRAGS, NKT, NFO>(
                &s,
                &mut p_pack,
                &mut o_acc,
                &mut m_row,
                &mut l_row,
            );
            // Stage 7: accumulate P*V into output fragments for this K/V tile.
            accumulate_values::<BF16, RFRAGS, NKT, NFO, PV_CHUNKS>(
                &mut o_acc,
                &p_pack,
                v_smem_base,
                &tile,
                layout,
            );

            thread::sync_threads();
            j += 1;
        }

        // Stage 8: normalize accumulated output and write output plus logsumexp.
        write_output::<BF16, RFRAGS, NFO>(o, lse, &o_acc, &m_row, &l_row, &cfg, &tile, &bases);
    }
}

fn main() {}
