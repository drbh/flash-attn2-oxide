# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "apache-tvm-ffi>=0.1.12",
#     "kernels>=0.16.0",
#     "numpy>=2.5.1",
#     "torch>=2.13.0",
# ]
# ///

from __future__ import annotations

import math
import os
from pathlib import Path

import torch
import tvm_ffi
from kernels import get_kernel, get_local_kernel

_FLASH = get_kernel("kernels-community/flash-attn2", version=2)

_MOD = get_local_kernel(
    Path(__file__).parent / ".." / "result" / "tvm-ffi01-cu128-x86_64-linux"
)


def fwd(
    q,
    k,
    v,
    alibi_slopes=None,
    softmax_scale=None,
    is_causal=False,
    window_size_left=-1,
    window_size_right=-1,
    softcap=0.0,
):
    """The raw tvm-ffi op is positional; keep the reference kwargs here."""
    return _MOD.fwd(
        q,
        k,
        v,
        alibi_slopes,
        softmax_scale,
        is_causal,
        window_size_left,
        window_size_right,
        softcap,
    )


def flash_ref(q, k, v, scale, causal, wl, wr, softcap, slopes):
    out = _FLASH.flash_attn_func(
        q,
        k,
        v,
        dropout_p=0.0,
        softmax_scale=scale,
        causal=causal,
        window_size=(wl, wr),
        softcap=softcap,
        alibi_slopes=slopes,
        return_attn_probs=True,
    )
    # (out, softmax_lse, S_dmask) with return_attn_probs=True.
    o = out[0] if isinstance(out, (tuple, list)) else out
    lse = out[1] if isinstance(out, (tuple, list)) and len(out) > 1 else None
    return o, lse


def check(name, ok, detail):
    print(f"  [{'ok ' if ok else 'FAIL'}] {name:<34} {detail}")
    assert ok, f"{name}: {detail}"


def run_case(
    device,
    name,
    b,
    h,
    hk,
    sq,
    sk,
    *,
    causal=False,
    wl=-1,
    wr=-1,
    softcap=0.0,
    alibi=False,
    scale=None,
    dtype=torch.float16,
    d=128,
):
    torch.manual_seed(0)
    q = torch.randn(b, sq, h, d, dtype=dtype, device=device)
    k = torch.randn(b, sk, hk, d, dtype=dtype, device=device)
    v = torch.randn(b, sk, hk, d, dtype=dtype, device=device)
    slopes = None
    if alibi:
        slopes = (
            2.0 ** (-8.0 * (torch.arange(h, device=device).float() + 1) / h)
        ).contiguous()
    ss = scale if scale is not None else 1.0 / math.sqrt(d)

    out, lse = fwd(
        q,
        k,
        v,
        softmax_scale=scale,
        is_causal=causal,
        window_size_left=wl,
        window_size_right=wr,
        softcap=softcap,
        alibi_slopes=slopes,
    )
    ref_out, ref_lse = flash_ref(q, k, v, ss, causal, wl, wr, softcap, slopes)

    # bf16's ~8-bit mantissa vs f16's 10 → looser bounds (both kernels bf16).
    atol, rtol, mtol, ltol = (
        (2e-3, 2.5e-2, 3e-3, 3e-2)
        if dtype == torch.float16
        else (1e-2, 5e-2, 8e-3, 8e-2)
    )
    o, r = out.float(), ref_out.float()
    fin = torch.isfinite(r)
    o_f, r_f = o[fin], r[fin]
    excess = ((o_f - r_f).abs() - (atol + rtol * r_f.abs())).max().item()
    mean_abs = (o_f - r_f).abs().mean().item()
    detail = f"mean|do|={mean_abs:.2e}"
    ok = bool(torch.isfinite(o_f).all().item()) and excess <= 0.0 and mean_abs < mtol
    if ref_lse is not None:
        rl = ref_lse.float()
        f2 = torch.isfinite(rl) & torch.isfinite(lse)
        lse_err = (lse[f2] - rl[f2]).abs().max().item() if f2.any() else 0.0
        detail += f" max_lse_err={lse_err:.2e}"
        ok = ok and lse_err < ltol
    check(name, ok, detail)


def main():
    assert torch.cuda.is_available(), "needs a CUDA GPU"
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(device)}\n")
    print("gold parity vs precompiled kernels-community/flash-attn2:")

    run_case(device, "full mha", 2, 4, 4, 256, 256)
    run_case(device, "causal mha", 2, 4, 4, 256, 256, causal=True)
    run_case(device, "causal gqa (h8,hk2)", 2, 8, 2, 256, 256, causal=True)
    run_case(device, "full mqa (h4,hk1)", 1, 4, 1, 192, 192)
    run_case(device, "causal sq<sk (256/512)", 1, 4, 4, 256, 512, causal=True)
    run_case(device, "custom scale", 2, 4, 4, 256, 256, causal=True, scale=0.05)
    run_case(device, "local causal (wl=64)", 2, 4, 4, 256, 256, causal=True, wl=64)
    run_case(device, "symmetric window 64/64", 1, 4, 4, 256, 256, wl=64, wr=64)
    run_case(device, "softcap 30 causal", 2, 4, 4, 256, 256, causal=True, softcap=30.0)
    run_case(device, "softcap 50 full", 1, 4, 4, 192, 192, softcap=50.0)
    run_case(device, "alibi causal", 2, 4, 4, 256, 256, causal=True, alibi=True)
    run_case(device, "alibi full", 1, 4, 4, 192, 192, alibi=True)
    run_case(
        device, "alibi local (wl=64)", 1, 4, 4, 256, 256, causal=True, wl=64, alibi=True
    )
    run_case(
        device,
        "softcap+alibi+gqa causal",
        2,
        8,
        2,
        256,
        256,
        causal=True,
        softcap=20.0,
        alibi=True,
    )
    run_case(device, "long causal 1x8x2048", 1, 8, 8, 2048, 2048, causal=True)
    # Sliding-window regression net (asymmetric bounds, tile-edge boundaries,
    # windows smaller than one 64-key tile, sq != sk, long seqs that exercise
    # the leading-tile skip).
    run_case(device, "window wr only (wr=32)", 1, 4, 4, 256, 256, wr=32)
    run_case(device, "window wl only (wl=32)", 1, 4, 4, 256, 256, wl=32)
    run_case(device, "tiny window causal wl=16", 1, 4, 4, 256, 256, causal=True, wl=16)
    run_case(device, "zero window causal wl=0", 1, 4, 4, 256, 256, causal=True, wl=0)
    run_case(
        device, "tile-edge window wl=64 s512", 1, 4, 4, 512, 512, causal=True, wl=64
    )
    run_case(
        device, "tile-edge window wl=128 s512", 1, 4, 4, 512, 512, causal=True, wl=128
    )
    run_case(device, "asym window wl=200 wr=8", 1, 4, 4, 512, 512, wl=200, wr=8)
    run_case(device, "window sq<sk (wl=64)", 1, 4, 4, 128, 384, causal=True, wl=64)
    run_case(device, "window sq>sk (wl=64)", 1, 4, 4, 384, 256, causal=True, wl=64)
    run_case(device, "odd window 333 wl=70", 1, 4, 4, 333, 333, causal=True, wl=70)
    run_case(
        device, "long window 2048 wl=256", 1, 8, 8, 2048, 2048, causal=True, wl=256
    )
    run_case(
        device,
        "long window bf16 wl=512",
        1,
        4,
        4,
        2048,
        2048,
        causal=True,
        wl=512,
        dtype=torch.bfloat16,
    )
    run_case(
        device, "d64 window causal wl=96", 1, 4, 4, 512, 512, causal=True, wl=96, d=64
    )
    run_case(
        device,
        "window+alibi+gqa wl=100",
        2,
        8,
        2,
        512,
        512,
        causal=True,
        wl=100,
        alibi=True,
    )
    # Arbitrary (non-multiple-of-64) sequence lengths.
    run_case(device, "odd full 200", 2, 4, 4, 200, 200)
    run_case(device, "odd causal 333", 2, 4, 4, 333, 333, causal=True)
    run_case(device, "odd causal 1000", 1, 8, 8, 1000, 1000, causal=True)
    run_case(device, "odd gqa causal 130", 2, 8, 2, 130, 130, causal=True)
    run_case(device, "odd sq<sk 100/250", 1, 4, 4, 100, 250, causal=True)
    run_case(
        device,
        "odd window softcap 300",
        1,
        4,
        4,
        300,
        300,
        causal=True,
        wl=100,
        softcap=30.0,
    )
    run_case(device, "odd alibi full 150", 1, 4, 4, 150, 150, alibi=True)

    print("\nhead-dim buckets (32/64/96/192/256; 128 covered above):")
    for d in (32, 64, 96, 192, 256):
        run_case(device, f"d{d} full mha", 2, 4, 4, 256, 256, d=d)
        run_case(device, f"d{d} causal mha", 2, 4, 4, 256, 256, causal=True, d=d)
        run_case(device, f"d{d} causal gqa", 2, 8, 2, 256, 256, causal=True, d=d)
        run_case(
            device,
            f"d{d} softcap causal",
            1,
            4,
            4,
            192,
            192,
            causal=True,
            softcap=30.0,
            d=d,
        )
        run_case(
            device,
            f"d{d} alibi causal",
            2,
            4,
            4,
            256,
            256,
            causal=True,
            alibi=True,
            d=d,
        )
        run_case(device, f"d{d} odd causal 333", 1, 4, 4, 333, 333, causal=True, d=d)
    # A couple of bf16 non-128 head dims too.
    run_case(
        device,
        "d32 bf16 causal",
        2,
        4,
        4,
        256,
        256,
        causal=True,
        dtype=torch.bfloat16,
        d=32,
    )
    run_case(
        device,
        "d64 bf16 causal",
        2,
        4,
        4,
        256,
        256,
        causal=True,
        dtype=torch.bfloat16,
        d=64,
    )
    run_case(
        device,
        "d256 bf16 causal",
        1,
        4,
        4,
        256,
        256,
        causal=True,
        dtype=torch.bfloat16,
        d=256,
    )

    print("\nnon-bucket head dims (zero-filled in-kernel up to the bucket):")
    # Each runs in the next compiled bucket: 8->32, 48->64, 80->96, 104->128,
    # 160->192, 200/224->256. head_size must be a multiple of 8, matching the
    # C++ mha_fwd (the reference's *python* wrapper pads other sizes; ours
    # rejects them — see the rejection checks below).
    for d in (8, 48, 80, 104, 160, 224):
        run_case(device, f"d{d} causal mha", 2, 4, 4, 256, 256, causal=True, d=d)
    run_case(device, "d72 gqa causal", 2, 8, 2, 200, 200, causal=True, d=72)
    run_case(
        device, "d144 alibi causal", 1, 4, 4, 192, 192, causal=True, alibi=True, d=144
    )
    run_case(
        device,
        "d200 bf16 causal",
        1,
        4,
        4,
        256,
        256,
        causal=True,
        dtype=torch.bfloat16,
        d=200,
    )

    print("\nbf16:")
    bf = torch.bfloat16
    run_case(device, "bf16 full mha", 2, 4, 4, 256, 256, dtype=bf)
    run_case(device, "bf16 causal mha", 2, 4, 4, 256, 256, causal=True, dtype=bf)
    run_case(device, "bf16 causal gqa", 2, 8, 2, 256, 256, causal=True, dtype=bf)
    run_case(
        device,
        "bf16 softcap causal",
        2,
        4,
        4,
        256,
        256,
        causal=True,
        softcap=30.0,
        dtype=bf,
    )
    run_case(
        device,
        "bf16 alibi causal",
        2,
        4,
        4,
        256,
        256,
        causal=True,
        alibi=True,
        dtype=bf,
    )
    run_case(
        device, "bf16 local (wl=64)", 2, 4, 4, 256, 256, causal=True, wl=64, dtype=bf
    )
    run_case(device, "bf16 odd causal 333", 2, 4, 4, 333, 333, causal=True, dtype=bf)
    run_case(
        device, "bf16 long causal 2048", 1, 8, 8, 2048, 2048, causal=True, dtype=bf
    )

    print("\nstrided views (zero-copy [B,H,S,D] transposes, sliced heads):")
    torch.manual_seed(0)
    d = 128
    qt = torch.randn(2, 8, 256, d, dtype=torch.float16, device=device).transpose(1, 2)
    kt = torch.randn(2, 2, 256, d, dtype=torch.float16, device=device).transpose(1, 2)
    vt = torch.randn(2, 2, 256, d, dtype=torch.float16, device=device).transpose(1, 2)
    out, lse = fwd(qt, kt, vt, is_causal=True)
    ref_out, ref_lse = flash_ref(
        qt.contiguous(),
        kt.contiguous(),
        vt.contiguous(),
        1.0 / math.sqrt(d),
        True,
        -1,
        -1,
        0.0,
        None,
    )
    err = (out.float() - ref_out.float()).abs().max().item()
    lerr = (lse.float() - ref_lse.float()).abs().max().item()
    check(
        "strided gqa causal",
        err < 2e-2 and lerr < 3e-2,
        f"max|do|={err:.2e} lse={lerr:.2e}",
    )

    print("\nrejections (contract violations must raise):")

    def raises(fn):
        try:
            fn()
        except (ValueError, TypeError):
            return True
        return False

    q = torch.randn(1, 128, 4, 264, dtype=torch.float16, device=device)
    check("reject head > 256", raises(lambda: fwd(q, q, q)), "raises")
    # head_size must be a multiple of 8, like the C++ mha_fwd (the old torch
    # wrapper padded arbitrary sizes; the kernel-native path rejects them).
    q = torch.randn(1, 128, 4, 100, dtype=torch.float16, device=device)
    check("reject head % 8 != 0", raises(lambda: fwd(q, q, q)), "raises")

    print("\nPASSED (matches the precompiled reference kernel)")


if __name__ == "__main__":
    main()
