from ._ops import ops


def flash_attn_fwd(q, k, v, o, causal: bool = False):
    """Fused flash-attention forward: ``o = softmax(q·kᵀ / sqrt(128)) · v``.

    ``q``/``k``/``v``/``o`` are contiguous float16 CUDA tensors of identical
    shape ``[B, H, S, 128]`` on the same device, with ``S`` a positive multiple
    of 64. ``o`` is written in place and must not alias the inputs. The kernel
    launches on the caller's current CUDA stream and does not synchronize.
    """
    ops.flash_attn_fwd(q, k, v, o, causal)
    return o


__all__ = ["flash_attn_fwd"]
