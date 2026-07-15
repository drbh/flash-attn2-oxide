# flash-attn2-oxide

FlashAttention-2 forward pass written in Rust ([cuda-oxide] device code),
exposed through the stable [TVM FFI] ABI so PyTorch tensors pass in zero-copy
with **no custom Python bindings** — the `.so` is loaded with
`tvm_ffi.load_module` and called directly.

It matches the Dao-AILab flash-attn2 **`fwd` semantics** (fp16 and bf16, any
multiple-of-8 head dim ≤ 256): the `[B, S, H, D]` layout **including strided
views** (no host copies), kernel-native GQA/MQA, arbitrary `softmax_scale` and
seqlens, causal / full / sliding-window masking, logit softcapping, ALiBi, and
the `softmax_lse` output. Everything — layout, GQA, defaults, window
normalization, output allocation — happens in the Rust `fwd` op; there is no
Python logic anywhere.

```python
import torch, tvm_ffi
mod = tvm_ffi.load_module("target/release/libflash_attn2_oxide.so")

q = torch.randn(1, 2048, 32, 128, dtype=torch.float16, device="cuda")  # [B,S,H,D]
k = torch.randn(1, 2048, 8, 128, dtype=torch.float16, device="cuda")   # GQA: Hk < H
v = torch.randn_like(k)
# fwd(q, k, v, alibi_slopes, softmax_scale, is_causal, window_left, window_right, softcap)
out, lse = mod.fwd(q, k, v, None, None, True, -1, -1, 0.0)
out, lse = mod.fwd(q, k, v, None, None, True, 256, -1, 30.0)  # window + softcap
```

The op is **positional** (the TVM FFI ABI has no keywords):
`fwd(q, k, v, alibi_slopes_or_None, softmax_scale_or_None, is_causal,
window_size_left, window_size_right, softcap)` returns `[out, softmax_lse]`
(an `ffi.Array`; elements arrive as framework tensors) — `out` is
`[B, S, H, D]` in `q`'s dtype, `softmax_lse` is `[B, H, S]` f32. `q`/`k`/`v`
must share dtype (fp16 or bf16); `k`/`v` may have fewer heads than `q`
(GQA/MQA, resolved in-kernel via `kv_head = head / (H/Hk)`). Inputs may be
**strided views** — only the head dim must be contiguous; base pointers must be
16-byte aligned and batch/seq/head strides multiples of 8 elements (the
`cp.async` staging granularity; any transpose/slice of a contiguous
multiple-of-8-head-dim tensor qualifies). Inputs cross the boundary as DLPack
views; the outputs are allocated **through the calling framework's allocator**
(`TVMFFIEnvTensorAlloc` → torch's caching allocator under torch) and the kernel
launches on the caller's current CUDA stream via `TVMFFIEnvGetStream`.

Head dims: the kernel compiles the six `HEADDIM_SWITCH` buckets
(32/64/96/128/192/256); any multiple-of-8 head size ≤ 256 runs in the next
bucket up with the staging **zero-filling the tail columns in-kernel** (zero
tails leave Q·Kᵀ unchanged and the epilogue skips the padded output columns) —
no host-side padding or slicing. Like the C++ `mha_fwd`, `head_size % 8 != 0`
raises (the reference's Python wrapper pads those; ours has no Python).

**Not yet implemented** (raise a clear error): head dims > 256 or not
multiples of 8, variable-length (`cu_seqlens`), dropout, and the backward
pass.

## Layout

| path | purpose |
| --- | --- |
| `kernels/` | cuda-oxide **device crate**: the `#[kernel]` + `#[device]` helpers, compiled to PTX by `cargo oxide build` |
| `kernels-ptx/` | generated PTX, embedded by the host crate |
| `src/lib.rs` | **host crate**: the `fwd` tvm-ffi op — validates strided DLPack tensors, allocates outputs via the env allocator, loads PTX onto the device's primary context, launches |
|  `tvm-ffi-ext/flash_attn2_oxide/` | zero-logic re-export of the op (`fwd = ops.fwd`) — exists only because kernel-builder requires the python dir |
| `tests/test_fwd.py` | feature parity vs a torch reference of the flash-attn2 score math |
| `tests/test_gold.py` | gold parity vs the precompiled `kernels-community/flash-attn2` kernel |

The kernel is the FA2-style `mma.sync` tensor-core kernel: online softmax over
64- or 32-key tiles with `cp.async` double buffering, Q register-resident, P
packed to 16-bit in the softmax epilogue and fed back to `mma.sync` without a
shared-memory round trip. The CTA tile shape is **selected per head-dim bucket
and masking at launch** (`flash_tile` in `src/lib.rs`), mirroring the C++
per-arch selection: buckets ≥ 96 default to 128 query rows / 8 warps / 64-key
tiles; d32/d64 use 64 rows / 4 warps (2+ CTAs/SM); d192/d256 always run a
32-key-tile variant (the halved tile double-buffers within the smem budget and
halves the live S/P registers — their 64-key shapes must single-buffer and
spill); and non-causal, non-windowed d96 on grids big enough to fill 2 CTAs/SM
runs the C++ sm86/89 non-causal shape, 128 rows / **4 warps** / 32-key tiles
with two stacked 16-row MMA row-fragments per warp (each staged K/V fragment
feeds both row-fragments' mmas), whose ~27 KiB smem and 255-reg / 128-thread
footprint co-resides two CTAs per SM. The KV loop visits only the tiles a Q
tile can see —
it starts at the first row's left window bound and stops after the last row's
right bound, so causal work is halved and sliding-window attention is O(S·W)
rather than O(S²) — and interior tiles that provably contain no masked element
skip the mask comparisons entirely. The online softmax runs in the **log2
domain** like the reference: log2(e) is folded into the softmax scale (and the
ALiBi slope) once per CTA, every exponential is a raw `ex2.approx`, and the
epilogue converts back (`lse = (m + lg2 l)·ln 2`). The per-element score
transform (softcap → scale → ALiBi → window mask) and the `softmax_lse` output
match flash-attn2's `set_params_fprop` / `mask.h` / `alibi.h` / `softmax.h`.

## Op contract

`fwd(q, k, v, alibi_slopes, softmax_scale, is_causal, window_size_left,
window_size_right, softcap)` consumes native `[B, S, H, D]` tensors zero-copy:
the kernel derives `b = bh / H`, `head = bh % H`, `kv_head = head / (H/Hk)`
from `gridDim.y` and addresses Q/K/V through per-tensor batch/seq/head strides
(u32 units, head dim contiguous). `alibi_slopes` is `None` or f32 CUDA
contiguous `[H]` / `[B, H]`; `softmax_scale` `None` defaults to `1/sqrt(D)`;
windows are normalized exactly like flash's `set_params_fprop`; softcap folds
to `scale = softcap, tanh_scale = softmax_scale/softcap`. Contract violations
raise `ValueError`/`TypeError` through the FFI.

## Build

### Kernel Hub variants (kernel-builder)

The repo is a [kernel-builder] project (`build.toml` + `flake.nix`, using the
`[rust-kernel.*]` cargo support): the host crate is built as a static library
into the tvm-ffi extension, yielding manylinux_2_28-compliant variants loadable
with HF [`kernels`]. Crate dependencies come from `Cargo.lock` (cuda-oxide is a
pinned git dep — no sibling checkout needed for this path).

```bash
# one variant (CUDA 12.8); ./result -> the built variant
nix build '.#redistributable."tvm-ffi01-cu128-x86_64-linux"' -L

# every variant, bundled for upload
nix build .#bundle -L

# list the variant names
nix eval .#packages.x86_64-linux.variants

# dev shell with the built variant on PYTHONPATH (runs tests/)
nix develop
```

Gotchas: nix only sees **git-tracked** files, so the repo needs at least one
commit and `kernels-ptx/*.ptx` must be committed (`git add -f`; it is the build
input for the hermetic host build — the sandbox cannot run `cargo oxide`).
After changing the kernel-builder checkout referenced in `flake.nix`, run
`nix flake update kernel-builder`.

Check the built variant against the reference kernel:

```bash
uv run validate.py    # numerics vs kernels-community/flash-attn2
uv run benchmark.py   # throughput vs kernels-community/flash-attn2
```

### Regenerating the device PTX

Requires a sibling `../cuda-oxide` checkout and a venv providing
`tvm-ffi-config` (the `apache-tvm-ffi` pip package):

```bash
uv venv --python 3.13 && uv pip install -p .venv/bin/python torch apache-tvm-ffi

# device PTX + host cdylib in one shot (interop mode):
PATH="$PWD/.venv/bin:$PATH" nix develop path:../cuda-oxide \
  --command ../cuda-oxide/target/debug/cargo-oxide oxide build
```

Commit the regenerated `kernels-ptx/*.ptx` afterwards.

### Host-only local iteration

Once `kernels-ptx/` is up to date, `cargo build --release` (with
`tvm-ffi-config` on `PATH`) rebuilds the standalone cdylib alone — loadable
with `tvm_ffi.load_module`, but linked against the system glibc, so it is not
distributable; use the nix build for that.

Test (loads `target/release/libflash_attn2_oxide.so` directly; override with
`FA2_OXIDE_SO=/path/to/variant.so`):

```bash
.venv/bin/python tests/test_fwd.py    # torch-reference parity
.venv/bin/python tests/test_gold.py   # gold parity vs the Dao-AILab binary
```

## Status / notes

- Feature parity for the fp16 **and bf16** forward is verified on an RTX 4090
  (sm_89) two ways: against a torch reference of the flash-attn2 score math
  (`tests/test_fwd.py`), and — the gold check — against the **precompiled
  Dao-AILab flash-attn2** kernel itself (`kernels-community/flash-attn2`, fetched
  via HF `kernels`; `tests/test_gold.py`). Full, causal, GQA/MQA (kernel-native),
  unequal query/key lengths, all multiple-of-8 head dims ≤ 256 (buckets and
  in-kernel zero-filled non-bucket sizes), strided views, custom scale, sliding
  window, softcap, and ALiBi (and combinations) all match the reference binary —
  fp16 output mean abs err ~5e-6–1e-5 (bf16 ~1e-4), `softmax_lse` max err
  ~1e-6–1e-5.
- Throughput (head dim 128, RTX 4090) is ~0.71–0.81x of the precompiled
  Dao-AILab reference kernel (`benchmark.py`); other buckets: d96 ~0.77x,
  d64 ~0.87x, d192 ~0.78x, d256 ~0.85x (~0.72x causal). The default tile is
  the **128-query-row / 8-warp** CTA (buckets ≥ 96) with `cp.async`
  double-buffered 64-key K/V staging (tile j+1 prefetches while the tensor
  cores consume tile j) — each staged K/V tile is reused by all 8 warps.
  d32/d64 keep the 64-row / 4-warp tile: their smem footprint fits 2+ CTAs/SM
  at 128 threads, which measures faster than one 256-thread CTA. Per-bucket
  tile selection at launch (PARITY item 1) added: d192/d256 always run
  **32-key tiles** (double-buffered where the 64-key working set had to
  single-buffer, and zero ptxas spill where the 64-key shapes spilled) —
  +7% at d192, **+28–35% at d256**; non-causal d96 on ≥ 2-CTA/SM grids runs
  the C++ sm86/89 128×32 / 4-warp shape (two CTAs co-reside per SM), +7%.
  The same 4-warp shape for **d128** was implemented and measured
  **break-even at best** (its o_acc+q_frag register set needs ~232 regs and
  ptxas spills at the 255-reg cap, eating the 2-CTA/SM win; ~0.64x on
  1-CTA/SM grids), so d128 keeps the 64-key 8-warp tile — getting the
  reference's 2-CTA d128 shape needs Q staged in (swizzled, unpadded) smem to
  free its 64 q_frag registers, like the C++ kernel's 48 KiB Q+K+V layout.
  The 128-row restructure took hdim-128 from ~0.58–0.63x to ~0.67–0.74x; the
  log2-domain softmax (and a d256-only skip of the accumulator rescale when
  the running max is unchanged) added another ~3% at d128, ~6% at d64, ~7–9%
  at d256; packing P to 16-bit inside the softmax epilogue (halving its live
  registers) added ~2% at d128 and ~4% at d64. Measured dead ends, kept as
  comments in the kernel: splitting K/V into separate `cp.async` commit
  groups (~4% slower — the double-buffered prefetch already gives V a full
  tile of flight time) and `.cg` (L1-bypass) K/V staging (+1–7% slower — K/V
  lines get L1 reuse across the GQA/multi-CTA residents of an SM).
- The `.so` links `libtvm_ffi.so` from the venv's `apache-tvm-ffi` package
  (rpath is baked in by `build.rs`). `libcuda` is resolved from the process
  (any torch process already has the real driver loaded).
- Hugging Face `kernels` integration is done: kernel-builder builds
  `tvm-ffi01-*` variants from this repo (see Build above), verified against the
  reference kernel with `validate.py` / `benchmark.py`.

[cuda-oxide]: ../cuda-oxide
[TVM FFI]: https://github.com/apache/tvm-ffi
[kernel-builder]: https://github.com/huggingface/kernels
[`kernels`]: https://github.com/huggingface/kernels
