"""Reference-compatible ``fwd`` over the flash-attn2-oxide tvm-ffi kernel.

Mirrors the Dao-AILab flash-attn2 ``fwd`` signature and ``[B, S, H, D]`` layout
so callers written against flash-attn2 work unchanged, for the subset we
implement: fp16, head dim 128, seqlens a multiple of 64, arbitrary
``softmax_scale``, causal / full / sliding-window masking, logit softcapping,
ALiBi, GQA/MQA, and a ``softmax_lse`` output. Backward, varlen (``cu_seqlens``),
dropout, bf16, other head dims, and non-multiple-of-64 seqlens are not
implemented and raise a clear error.

The heavy lifting (layout transpose, GQA head-broadcast) is done here in torch
for now — correct but with copies; the zero-copy fast path is future work. The
tvm-ffi primitive underneath consumes contiguous ``[bh, seq, 128]`` tensors.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional

import torch
import tvm_ffi

_LIB = Path(__file__).resolve().parents[2] / "target" / "release" / "libflash_attn2_oxide.so"
_MOD = tvm_ffi.load_module(str(_LIB))

_HEAD_DIM = 128
_BLOCK = 64


def _normalize_window(is_causal: bool, wl: int, wr: int, seqlen_k: int) -> tuple[int, int, int]:
    """Replicate flash's window normalization (flash_api.cpp set_params_fprop).

    Returns (window_left, window_right, alibi_causal) where -1 means unbounded
    on that side and alibi_causal marks the pure-causal ALiBi (col-only) form.
    """
    if wl >= seqlen_k:
        wl = -1
    if wr >= seqlen_k:
        wr = -1
    if is_causal:
        wr = 0
    alibi_causal = 1 if (wl < 0 and wr == 0) else 0
    # A bound on one side leaves the other unbounded but expressed as seqlen_k,
    # which the kernel's mask treats as "never triggers" — i.e. unbounded.
    if wl < 0 and wr >= 0:
        wl = seqlen_k
    if wl >= 0 and wr < 0:
        wr = seqlen_k
    return wl, wr, alibi_causal


def fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    alibi_slopes: Optional[torch.Tensor] = None,
    p_dropout: float = 0.0,
    softmax_scale: Optional[float] = None,
    is_causal: bool = False,
    window_size_left: int = -1,
    window_size_right: int = -1,
    softcap: float = 0.0,
    return_softmax: bool = False,
    gen: Optional[object] = None,
) -> List[torch.Tensor]:
    """Flash-attention forward. ``q``/``k``/``v`` are ``[B, S, H, D]`` fp16 CUDA
    tensors (``k``/``v`` may have fewer heads for GQA/MQA). Returns
    ``[out, softmax_lse]`` — ``out`` is ``[B, S, H, D]``, ``softmax_lse`` is
    ``[B, H, S]`` f32.
    """
    if p_dropout != 0.0:
        raise NotImplementedError("dropout (p_dropout > 0) is not implemented")
    if return_softmax:
        raise NotImplementedError("return_softmax is not implemented (no dropout path)")
    for name, t in (("q", q), ("k", k), ("v", v)):
        if not t.is_cuda:
            raise ValueError(f"{name} must be a CUDA tensor")
        if t.dtype != torch.float16:
            raise NotImplementedError(f"{name} must be float16 (bf16 not yet implemented)")
        if t.dim() != 4:
            raise ValueError(f"{name} must be 4-D [B, S, H, D]")

    b, sq, h, d = q.shape
    sk, hk = k.shape[1], k.shape[2]
    if d != _HEAD_DIM:
        raise NotImplementedError(f"head dim must be {_HEAD_DIM}, got {d}")
    if k.shape[3] != d or v.shape[3] != d or v.shape[1] != sk or v.shape[2] != hk:
        raise ValueError("k, v must share [B, Sk, Hk, D]")
    if sq % _BLOCK or sk % _BLOCK:
        raise NotImplementedError(f"seqlens must be multiples of {_BLOCK}, got q={sq}, k={sk}")
    if h % hk != 0:
        raise ValueError(f"num_heads ({h}) must be a multiple of num_heads_k ({hk})")

    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(d)

    # Softcap fold: s = scale * tanh(raw * tanh_scale). Off -> tanh_scale 0.
    if softcap > 0.0:
        scale_eff, tanh_scale = softcap, softmax_scale / softcap
    else:
        scale_eff, tanh_scale = softmax_scale, 0.0

    wl, wr, alibi_causal = _normalize_window(is_causal, window_size_left, window_size_right, sk)

    # [B, S, H, D] -> contiguous [B*H, S, D]; GQA broadcasts k/v heads.
    r = h // hk
    qc = q.transpose(1, 2).reshape(b * h, sq, d).contiguous()
    kc = k.transpose(1, 2).repeat_interleave(r, dim=1).reshape(b * h, sk, d).contiguous()
    vc = v.transpose(1, 2).repeat_interleave(r, dim=1).reshape(b * h, sk, d).contiguous()

    o_bhsd = torch.empty(b * h, sq, d, dtype=torch.float16, device=q.device)
    lse = torch.empty(b * h, sq, dtype=torch.float32, device=q.device)

    has_alibi = alibi_slopes is not None
    if has_alibi:
        sl = alibi_slopes.to(device=q.device, dtype=torch.float32)
        if sl.dim() == 1:  # [H] -> broadcast over batch
            sl = sl.view(1, h).expand(b, h)
        alibi_t = sl.reshape(b * h).contiguous()
    else:
        alibi_t = torch.zeros(1, dtype=torch.float32, device=q.device)

    params = torch.tensor(
        [scale_eff, tanh_scale, float(wl), float(wr), float(int(has_alibi)), float(alibi_causal)],
        dtype=torch.float64,
    )  # CPU

    _MOD.flash_attn_fwd(qc, kc, vc, o_bhsd, lse, alibi_t, params)

    out_bshd = o_bhsd.view(b, h, sq, d).transpose(1, 2).contiguous()  # [B, S, H, D]
    if out is not None:
        out.copy_(out_bshd)
        out_bshd = out
    softmax_lse = lse.view(b, h, sq)  # [B, H, S]
    return [out_bshd, softmax_lse]
