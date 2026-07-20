// CUDA Oxide kernel export specs mapping public entry names to core specializations.

use cuda_device::{DisjointSlice, kernel, launch_bounds};

use crate::flash_attn_core;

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

pub struct Flash<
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
>;

impl<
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
> FlashSpec
    for Flash<
        BF16,
        HD,
        NFQ,
        NFO,
        BLOCK_ROWS,
        KEYS,
        RFRAGS,
        THREADS,
        NKT,
        PV_CHUNKS,
        Q_FRAGS,
        S_FRAGS,
        O_FRAGS,
        ROWS,
    >
{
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
            flash_attn_core::<
                BF16,
                HD,
                NFQ,
                NFO,
                BLOCK_ROWS,
                KEYS,
                RFRAGS,
                THREADS,
                NKT,
                PV_CHUNKS,
                Q_FRAGS,
                S_FRAGS,
                O_FRAGS,
                ROWS,
            >(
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

#[allow(non_camel_case_types)]
pub type d32 = Flash<false, 32, 2, 4, 64, 64, 1, 128, 8, 4, 2, 8, 4, 2>;
#[allow(non_camel_case_types)]
pub type d32_bf16 = Flash<true, 32, 2, 4, 64, 64, 1, 128, 8, 4, 2, 8, 4, 2>;
#[allow(non_camel_case_types)]
pub type d64 = Flash<false, 64, 4, 8, 64, 64, 1, 128, 8, 4, 4, 8, 8, 2>;
#[allow(non_camel_case_types)]
pub type d64_bf16 = Flash<true, 64, 4, 8, 64, 64, 1, 128, 8, 4, 4, 8, 8, 2>;
#[allow(non_camel_case_types)]
pub type d96 = Flash<false, 96, 6, 12, 128, 64, 1, 256, 8, 4, 6, 8, 12, 2>;
#[allow(non_camel_case_types)]
pub type d96_bf16 = Flash<true, 96, 6, 12, 128, 64, 1, 256, 8, 4, 6, 8, 12, 2>;
#[allow(non_camel_case_types)]
pub type d128 = Flash<false, 128, 8, 16, 128, 64, 1, 256, 8, 4, 8, 8, 16, 2>;
#[allow(non_camel_case_types)]
pub type d128_bf16 = Flash<true, 128, 8, 16, 128, 64, 1, 256, 8, 4, 8, 8, 16, 2>;
#[allow(non_camel_case_types)]
pub type d192 = Flash<false, 192, 12, 24, 128, 64, 1, 256, 8, 4, 12, 8, 24, 2>;
#[allow(non_camel_case_types)]
pub type d192_bf16 = Flash<true, 192, 12, 24, 128, 64, 1, 256, 8, 4, 12, 8, 24, 2>;
#[allow(non_camel_case_types)]
pub type d256 = Flash<false, 256, 16, 32, 128, 64, 1, 256, 8, 4, 16, 8, 32, 2>;
#[allow(non_camel_case_types)]
pub type d256_bf16 = Flash<true, 256, 16, 32, 128, 64, 1, 256, 8, 4, 16, 8, 32, 2>;
#[allow(non_camel_case_types)]
pub type d96_k32 = Flash<false, 96, 6, 12, 128, 32, 2, 128, 4, 2, 12, 8, 24, 4>;
#[allow(non_camel_case_types)]
pub type d96_k32_bf16 = Flash<true, 96, 6, 12, 128, 32, 2, 128, 4, 2, 12, 8, 24, 4>;
#[allow(non_camel_case_types)]
pub type d128_k32 = Flash<false, 128, 8, 16, 128, 32, 2, 128, 4, 2, 16, 8, 32, 4>;
#[allow(non_camel_case_types)]
pub type d128_k32_bf16 = Flash<true, 128, 8, 16, 128, 32, 2, 128, 4, 2, 16, 8, 32, 4>;
#[allow(non_camel_case_types)]
pub type d192_k32 = Flash<false, 192, 12, 24, 128, 32, 1, 256, 4, 2, 12, 4, 24, 2>;
#[allow(non_camel_case_types)]
pub type d192_k32_bf16 = Flash<true, 192, 12, 24, 128, 32, 1, 256, 4, 2, 12, 4, 24, 2>;
#[allow(non_camel_case_types)]
pub type d256_k32 = Flash<false, 256, 16, 32, 128, 32, 1, 256, 4, 2, 16, 4, 32, 2>;
#[allow(non_camel_case_types)]
pub type d256_k32_bf16 = Flash<true, 256, 16, 32, 128, 32, 1, 256, 4, 2, 16, 4, 32, 2>;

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
#[launch_bounds(256)]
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
