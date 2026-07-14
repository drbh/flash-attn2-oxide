# flash-attn2-oxide

FlashAttention-2 forward pass written in Rust ([cuda-oxide] device code),
exposed through the stable [TVM FFI] ABI so PyTorch tensors pass in zero-copy
with **no custom Python bindings** — the `.so` is loaded with
`tvm_ffi.load_module` and called directly.

It matches the Dao-AILab flash-attn2 **`fwd` API** (single dtype, fp16): the
`[B, S, H, D]` layout, GQA/MQA, arbitrary `softmax_scale`, causal / full /
sliding-window masking, logit softcapping, ALiBi, and the `softmax_lse` output.

```python
import torch
from flash_attn2_oxide import fwd   # python/ on PYTHONPATH

q = torch.randn(1, 2048, 32, 128, dtype=torch.float16, device="cuda")  # [B,S,H,D]
k, v = torch.randn_like(q), torch.randn_like(q)
out, lse = fwd(q, k, v, is_causal=True)          # softmax(q·kᵀ·scale)·v
out, lse = fwd(q, k, v, softcap=30.0, window_size_left=256, is_causal=True)
```

`fwd(q, k, v, out=None, alibi_slopes=None, p_dropout=0.0, softmax_scale=None,
is_causal=False, window_size_left=-1, window_size_right=-1, softcap=0.0,
return_softmax=False, gen=None)` returns `[out, softmax_lse]` — `out` is
`[B, S, H, D]` fp16, `softmax_lse` is `[B, H, S]` f32. `k`/`v` may have fewer
heads than `q` (GQA/MQA). Tensors cross the boundary as DLPack views and the
kernel launches on the caller's current CUDA stream via `TVMFFIEnvGetStream`.

**Not yet implemented** (raise a clear error): bf16, head dims ≠ 128, seqlens
not a multiple of 64, dropout, `return_softmax`, variable-length
(`cu_seqlens`), and the backward pass.

## Layout

| path | purpose |
| --- | --- |
| `kernels/` | cuda-oxide **device crate**: the `#[kernel]` + `#[device]` helpers, compiled to PTX by `cargo oxide build` |
| `kernels-ptx/` | generated PTX, embedded by the host crate |
| `src/lib.rs` | **host crate**: the `flash_attn_fwd` tvm-ffi primitive — validates DLPack tensors, loads PTX onto the device's primary context, launches |
| `python/flash_attn2_oxide/` | the reference-compatible `fwd()` (layout, GQA, defaults) over the primitive |
| `tests/test_fwd.py` | feature parity vs a torch reference of the flash-attn2 score math |
| `tests/test_gold.py` | gold parity vs the precompiled `kernels-community/flash-attn2` kernel |

The kernel is the FA2-style `mma.sync` tensor-core kernel: online softmax over
64-key tiles with `cp.async` double buffering, Q register-resident, P fed back
to `mma.sync` without a shared-memory round trip. The per-element score
transform (softcap → scale → ALiBi → window mask) and the `softmax_lse` output
match flash-attn2's `set_params_fprop` / `mask.h` / `alibi.h` / `softmax.h`.

## Primitive contract

`fwd()` calls the low-level tvm-ffi op `flash_attn_fwd(q, k, v, o, lse, alibi,
params)` on contiguous `[bh, seq, 128]` tensors (`bh = B*H`; layout/GQA handled
in `fwd`). `params` is a CPU f64 vector `[scale, tanh_scale, window_left,
window_right, has_alibi, alibi_causal]`. Contract violations raise
`ValueError`/`TypeError` through the FFI.

## Build

Requirements: a sibling `../cuda-oxide` checkout (path deps), nix, and a venv
providing `tvm-ffi-config` (the `apache-tvm-ffi` pip package).

```bash
uv venv --python 3.13 && uv pip install -p .venv/bin/python torch apache-tvm-ffi

# device PTX + host cdylib in one shot (interop mode):
PATH="$PWD/.venv/bin:$PATH" nix develop path:../cuda-oxide \
  --command ../cuda-oxide/target/debug/cargo-oxide oxide build
```

The nix shell is only needed for the *device* build; once `kernels-ptx/` is
up to date, `cargo build --release` (with `tvm-ffi-config` on `PATH`) rebuilds
the host `.so` alone.

Test:

```bash
.venv/bin/python tests/test_fwd.py
```

## Status / notes

- Feature parity for the fp16 forward is verified on an RTX 4090 (sm_89)
  two ways: against a torch reference of the flash-attn2 score math
  (`tests/test_fwd.py`), and — the gold check — against the **precompiled
  Dao-AILab flash-attn2** kernel itself (`kernels-community/flash-attn2`, fetched
  via HF `kernels`; `tests/test_gold.py`). Full, causal, GQA/MQA, unequal
  query/key lengths, custom scale, sliding window, softcap, and ALiBi (and
  combinations) all match the reference binary — output mean abs err ~5e-6–1e-5,
  `softmax_lse` max err ~1e-6–1e-5.
- Throughput is ~0.69–0.77x of torch SDPA's FlashAttention backend. The kernel
  is the 64-query-row / 4-warp variant with `cp.async` double-buffered K/V
  staging (tile j+1 prefetches while the tensor cores consume tile j). The
  double buffering bought ~5% over the earlier synchronous-staging version;
  the remaining gap to the ~0.9x oxide-prims kernel is its **128-row / 8-warp**
  tile, which halves K/V global traffic (8 warps reuse each K/V tile instead of
  4) and gives more compute to hide the loads behind. That restructure is the
  next lever — see `PARITY.md` item 1.
- The `.so` links `libtvm_ffi.so` from the venv's `apache-tvm-ffi` package
  (rpath is baked in by `build.rs`). `libcuda` is resolved from the process
  (any torch process already has the real driver loaded).
- Hugging Face `kernels` integration (a `tvm-ffi*` build variant) is planned
  but intentionally out of scope until the kernel side is settled.

[cuda-oxide]: ../cuda-oxide
[TVM FFI]: https://github.com/apache/tvm-ffi
