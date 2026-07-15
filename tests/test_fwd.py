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


def ref_fwd(q, k, v, softmax_scale, is_causal, wl, wr, softcap, alibi_slopes):
    """Torch f32 reference for one flash-attn2 forward (user-level semantics)."""
    b, sq, h, d = q.shape
    sk, hk = k.shape[1], k.shape[2]
    r = h // hk
    qf = q.float().permute(0, 2, 1, 3)  # [B,H,Sq,D]
    kf = k.float().permute(0, 2, 1, 3).repeat_interleave(r, 1)
    vf = v.float().permute(0, 2, 1, 3).repeat_interleave(r, 1)
    scores = torch.einsum("bhqd,bhkd->bhqk", qf, kf)  # raw
    if softcap > 0:
        scores = softcap * torch.tanh(scores * (softmax_scale / softcap))
    else:
        scores = scores * softmax_scale
    off = sk - sq
    rows = torch.arange(sq, device=q.device).view(1, 1, sq, 1)
    cols = torch.arange(sk, device=q.device).view(1, 1, 1, sk)
    if alibi_slopes is not None:
        sl = alibi_slopes.float().to(q.device)
        sl = sl.view(1, h, 1, 1) if sl.dim() == 1 else sl.view(b, h, 1, 1)
        if is_causal and wl < 0:  # pure causal: col-only
            scores = scores + sl * cols.float()
        else:
            scores = scores - sl * (rows + off - cols).abs().float()
    right_bounded = is_causal or wr >= 0
    wr_eff = 0 if is_causal else wr
    mask = torch.zeros(1, 1, sq, sk, dtype=torch.bool, device=q.device)
    if right_bounded:
        mask = mask | (cols > rows + off + wr_eff)
    if wl >= 0:
        mask = mask | (cols < rows + off - wl)
    scores = scores.masked_fill(mask, float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)  # [B,H,Sq]
    p = torch.softmax(scores, dim=-1)
    out = torch.einsum("bhqk,bhkd->bhqd", p, vf)  # [B,H,Sq,D]
    return out.permute(0, 2, 1, 3), lse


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
):
    torch.manual_seed(0)
    q = torch.randn(b, sq, h, 128, dtype=torch.float16, device=device)
    k = torch.randn(b, sk, hk, 128, dtype=torch.float16, device=device)
    v = torch.randn(b, sk, hk, 128, dtype=torch.float16, device=device)
    slopes = None
    if alibi:
        slopes = 2.0 ** (-8.0 * (torch.arange(h, device=device).float() + 1) / h)
    ss = scale if scale is not None else 1.0 / math.sqrt(128)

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
    ref_out, ref_lse = ref_fwd(q, k, v, ss, causal, wl, wr, softcap, slopes)

    o, r = out.float(), ref_out.float()
    # Exclude fully-masked rows (NaN in the reference, e.g. causal sq>sk): the
    # kernel emits 0 there. Compare only finite reference entries.
    fin = torch.isfinite(r)
    o_f, r_f = o[fin], r[fin]
    excess = ((o_f - r_f).abs() - (2e-3 + 2.5e-2 * r_f.abs())).max().item()
    mean_abs = (o_f - r_f).abs().mean().item()
    out_finite = bool(torch.isfinite(o_f).all().item())
    finite = torch.isfinite(ref_lse) & torch.isfinite(lse)
    lse_err = (
        (lse[finite] - ref_lse[finite]).abs().max().item() if finite.any() else 0.0
    )
    ok = out_finite and excess <= 0.0 and mean_abs < 2e-3 and lse_err < 3e-2
    check(name, ok, f"mean|do|={mean_abs:.2e} max_lse_err={lse_err:.2e}")


def main():
    assert torch.cuda.is_available(), "needs a CUDA GPU"
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(device)}\n")
    print("parity vs torch reference (flash-attn2 score semantics):")

    # Core: full / causal, MHA.
    run_case(device, "full mha", 2, 4, 4, 256, 256)
    run_case(device, "causal mha", 2, 4, 4, 256, 256, causal=True)
    # GQA / MQA.
    run_case(device, "causal gqa (h8,hk2)", 2, 8, 2, 256, 256, causal=True)
    run_case(device, "full mqa (h4,hk1)", 1, 4, 1, 192, 192)
    # Unequal seqlen (cross-attention style).
    run_case(device, "causal sq!=sk (320/256)", 1, 4, 4, 320, 256, causal=True)
    run_case(device, "full sq!=sk (128/256)", 1, 4, 4, 128, 256)
    # Custom scale.
    run_case(device, "custom scale", 2, 4, 4, 256, 256, causal=True, scale=0.05)
    # Sliding window.
    run_case(device, "local causal (wl=64)", 2, 4, 4, 256, 256, causal=True, wl=64)
    run_case(device, "symmetric window 64/64", 1, 4, 4, 256, 256, wl=64, wr=64)
    # Softcap.
    run_case(device, "softcap 30 causal", 2, 4, 4, 256, 256, causal=True, softcap=30.0)
    run_case(device, "softcap 50 full", 1, 4, 4, 192, 192, softcap=50.0)
    # ALiBi.
    run_case(device, "alibi causal", 2, 4, 4, 256, 256, causal=True, alibi=True)
    run_case(device, "alibi full", 1, 4, 4, 192, 192, alibi=True)
    run_case(
        device, "alibi local (wl=64)", 1, 4, 4, 256, 256, causal=True, wl=64, alibi=True
    )
    # Combined.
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
    # Arbitrary (non-multiple-of-64) sequence lengths.
    run_case(device, "odd causal 333", 2, 4, 4, 333, 333, causal=True)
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
    run_case(device, "odd gqa causal 130", 2, 8, 2, 130, 130, causal=True)

    print("\nrejections (unsupported knobs must raise):")

    def raises(fn):
        try:
            fn()
        except (NotImplementedError, ValueError, TypeError):
            return True
        return False

    hd = torch.randn(1, 128, 4, 264, dtype=torch.float16, device=device)
    check("reject head > 256", raises(lambda: fwd(hd, hd, hd)), "raises")
    # Like the C++ reference, head_size must be a multiple of 8 (the old torch
    # wrapper padded arbitrary sizes; the kernel-native path rejects them).
    h9 = torch.randn(1, 128, 4, 9, dtype=torch.float16, device=device)
    check("reject head % 8 != 0", raises(lambda: fwd(h9, h9, h9)), "raises")
    f32 = torch.randn(1, 128, 4, 128, dtype=torch.float32, device=device)
    check("reject f32 dtype", raises(lambda: fwd(f32, f32, f32)), "raises")

    print("\nPASSED")


if __name__ == "__main__":
    main()
