"""Gold cross-check: flash_attn2_oxide.fwd vs the precompiled Dao-AILab
flash-attn2 (`kernels-community/flash-attn2`, fetched via HF `kernels`).

This is the real parity oracle — the actual reference kernel, not transcribed
math. Both are independent f16 flash implementations (different tile sizes and
accumulation order), so they agree to f16 tolerance rather than bit-exactly.

    .venv/bin/python tests/test_gold.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
from kernels import get_kernel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import flash_attn2_oxide as fa  # noqa: E402

_FLASH = get_kernel("kernels-community/flash-attn2", version=2)


def flash_ref(q, k, v, scale, causal, wl, wr, softcap, slopes):
    out = _FLASH.flash_attn_func(
        q, k, v,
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


def run_case(device, name, b, h, hk, sq, sk, *, causal=False, wl=-1, wr=-1,
             softcap=0.0, alibi=False, scale=None):
    torch.manual_seed(0)
    q = torch.randn(b, sq, h, 128, dtype=torch.float16, device=device)
    k = torch.randn(b, sk, hk, 128, dtype=torch.float16, device=device)
    v = torch.randn(b, sk, hk, 128, dtype=torch.float16, device=device)
    slopes = None
    if alibi:
        slopes = (2.0 ** (-8.0 * (torch.arange(h, device=device).float() + 1) / h)).contiguous()
    ss = scale if scale is not None else 1.0 / math.sqrt(128)

    out, lse = fa.fwd(q, k, v, softmax_scale=scale, is_causal=causal,
                      window_size_left=wl, window_size_right=wr, softcap=softcap,
                      alibi_slopes=slopes)
    ref_out, ref_lse = flash_ref(q, k, v, ss, causal, wl, wr, softcap, slopes)

    o, r = out.float(), ref_out.float()
    fin = torch.isfinite(r)
    o_f, r_f = o[fin], r[fin]
    excess = ((o_f - r_f).abs() - (2e-3 + 2.5e-2 * r_f.abs())).max().item()
    mean_abs = (o_f - r_f).abs().mean().item()
    detail = f"mean|do|={mean_abs:.2e}"
    ok = excess <= 0.0 and mean_abs < 3e-3
    if ref_lse is not None:
        rl = ref_lse.float()
        f2 = torch.isfinite(rl) & torch.isfinite(lse)
        lse_err = (lse[f2] - rl[f2]).abs().max().item() if f2.any() else 0.0
        detail += f" max_lse_err={lse_err:.2e}"
        ok = ok and lse_err < 3e-2
    check(name, ok, detail)


def main():
    assert torch.cuda.is_available(), "needs a CUDA GPU"
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(device)}\n")
    print("gold parity vs precompiled kernels-community/flash-attn2:")

    run_case(device, "full mha",              2, 4, 4, 256, 256)
    run_case(device, "causal mha",            2, 4, 4, 256, 256, causal=True)
    run_case(device, "causal gqa (h8,hk2)",   2, 8, 2, 256, 256, causal=True)
    run_case(device, "full mqa (h4,hk1)",     1, 4, 1, 192, 192)
    run_case(device, "causal sq<sk (256/512)", 1, 4, 4, 256, 512, causal=True)
    run_case(device, "custom scale",          2, 4, 4, 256, 256, causal=True, scale=0.05)
    run_case(device, "local causal (wl=64)",  2, 4, 4, 256, 256, causal=True, wl=64)
    run_case(device, "symmetric window 64/64", 1, 4, 4, 256, 256, wl=64, wr=64)
    run_case(device, "softcap 30 causal",     2, 4, 4, 256, 256, causal=True, softcap=30.0)
    run_case(device, "softcap 50 full",       1, 4, 4, 192, 192, softcap=50.0)
    run_case(device, "alibi causal",          2, 4, 4, 256, 256, causal=True, alibi=True)
    run_case(device, "alibi full",            1, 4, 4, 192, 192, alibi=True)
    run_case(device, "alibi local (wl=64)",   1, 4, 4, 256, 256, causal=True, wl=64, alibi=True)
    run_case(device, "softcap+alibi+gqa causal", 2, 8, 2, 256, 256, causal=True, softcap=20.0, alibi=True)
    run_case(device, "long causal 1x8x2048",  1, 8, 8, 2048, 2048, causal=True)
    # Arbitrary (non-multiple-of-64) sequence lengths.
    run_case(device, "odd full 200",          2, 4, 4, 200, 200)
    run_case(device, "odd causal 333",        2, 4, 4, 333, 333, causal=True)
    run_case(device, "odd causal 1000",       1, 8, 8, 1000, 1000, causal=True)
    run_case(device, "odd gqa causal 130",    2, 8, 2, 130, 130, causal=True)
    run_case(device, "odd sq<sk 100/250",     1, 4, 4, 100, 250, causal=True)
    run_case(device, "odd window softcap 300", 1, 4, 4, 300, 300, causal=True, wl=100, softcap=30.0)
    run_case(device, "odd alibi full 150",    1, 4, 4, 150, 150, alibi=True)

    print("\nPASSED (matches the precompiled reference kernel)")


if __name__ == "__main__":
    main()
