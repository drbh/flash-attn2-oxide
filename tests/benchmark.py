# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "apache-tvm-ffi>=0.1.12",
#     "kernels>=0.16.0",
#     "numpy>=2.5.1",
#     "torch>=2.13.0",
# ]
# ///
from pathlib import Path

import torch
from kernels import get_kernel, get_local_kernel

SRC = get_local_kernel(
    Path(__file__).parent / ".." / "result" / "tvm-ffi01-cu130-x86_64-linux"
)
REF = get_kernel("kernels-community/flash-attn2", version=2)


def src_fwd(
    q,
    k,
    v,
    *,
    alibi_slopes=None,
    softmax_scale=None,
    is_causal=False,
    window_size_left=-1,
    window_size_right=-1,
    softcap=0.0,
):
    """The tvm-ffi op is positional-only; adapt the reference kwargs."""
    return SRC.fwd(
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


WARMUP = 10
ITERS = 50

CASES = {
    "s512": {"s": 512},
    "s1024": {"s": 1024},
    "s2048": {"s": 2048},
    "s4096": {"s": 4096},
    "s2048-causal": {"s": 2048, "is_causal": True},
    "s4096-causal": {"s": 4096, "is_causal": True},
    "s2048-gqa": {"s": 2048, "h": 32, "hk": 8},
    "s2048-bf16": {"s": 2048, "dtype": torch.bfloat16},
    "s4096-window": {"s": 4096, "is_causal": True, "window_size_left": 512},
}


def bench(fn) -> float:
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(ITERS):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / ITERS


def run(name: str, spec: dict) -> None:
    spec = dict(spec)
    dtype = spec.pop("dtype", torch.float16)
    b = spec.pop("b", 2)
    h = spec.pop("h", 16)
    hk = spec.pop("hk", h)
    d = spec.pop("d", 128)
    s = spec.pop("s", 1024)

    torch.manual_seed(0)
    q = torch.randn(b, s, h, d, device="cuda", dtype=dtype)
    k = torch.randn(b, s, hk, d, device="cuda", dtype=dtype)
    v = torch.randn(b, s, hk, d, device="cuda", dtype=dtype)

    ms_src = bench(lambda: src_fwd(q, k, v, **spec))
    ms_ref = bench(lambda: REF.fwd(q, k, v, **spec))

    flops = 4 * b * h * s * s * d * (0.5 if spec.get("is_causal") else 1.0)
    tf_src = flops / (ms_src * 1e9)
    tf_ref = flops / (ms_ref * 1e9)
    print(
        f"{name:>13}  src {ms_src:7.3f} ms {tf_src:6.1f} TFLOP/s"
        f"  |  ref {ms_ref:7.3f} ms {tf_ref:6.1f} TFLOP/s"
        f"  |  src/ref {ms_ref / ms_src:4.2f}x"
    )


def main() -> None:
    print(f"{torch.cuda.get_device_name()}  warmup={WARMUP} iters={ITERS}")
    for name, spec in CASES.items():
        run(name, spec)


if __name__ == "__main__":
    main()
