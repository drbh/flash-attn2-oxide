"""flash-attn2-oxide: zero-logic re-export of the tvm-ffi ``fwd`` op.

The whole flash-attn2 ``fwd`` surface — ``[B, S, H, D]`` strided views,
GQA/MQA, head-dim buckets with in-kernel zero-fill, softmax_scale default,
window normalization, softcap fold, ALiBi, validation, and the
``[out, softmax_lse]`` return (allocated through the caller's framework
allocator) — is implemented in the Rust cdylib (``src/lib.rs``). This package
exists only because kernel-builder requires a ``tvm-ffi-ext`` python dir.

``fwd(q, k, v, alibi_slopes, softmax_scale, is_causal, window_size_left,
window_size_right, softcap)`` — positional (the TVM FFI ABI has no keywords).
"""

from ._ops import ops

fwd = ops.fwd

__all__ = ["fwd"]
