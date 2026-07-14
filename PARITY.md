# Parity checklist: matching the C++ FlashAttention-2

Actionable roadmap for bringing `flash-attn2-oxide` to feature/performance
parity with the vendored C++ kernel in
`../kernels-community/flash-attn2` (Dao-AILab FA2 + CUTLASS/CuTe).

Status legend: `[ ]` todo · `[~]` partial · `[x]` done.
Ordered roughly by value-per-effort. Each item notes where the C++ reference
lives so you can diff behavior.

Baseline (2026-07-14): fwd-only, fp16, headdim 128, seq%64, `[B,H,S,D]`
contiguous, causal flag. Verified on 4090 vs SDPA (mean err ~2e-5), perf
0.64–0.78x of torch's FA2 backend.

---

## 0. Correctness scaffolding (do first — everything below rides on it)

- [ ] Port a numeric reference test matrix into `tests/` that mirrors the C++
      test grid (`../kernels-community/flash-attn2/tests/`): sweep dtype ×
      headdim × seqlen (incl. non-multiples) × causal × MQA/GQA. Today
      `tests/test_flash_attn.py` only covers the happy path we support.
- [ ] Add a bit-exactness harness comparing against the C++ kernel directly
      (load both, feed identical `[B,H,S,D]`↔`[B,S,H,D]` transposed inputs),
      not just SDPA — catches masking/scaling drift the SDPA f32 ref hides.
- [ ] Wire a CI-able `make test` that runs the device build (nix) + pytest.

## 1. Performance to ~0.9x (highest value — the kernel already exists)

- [ ] **Port the 128-row `cp.async` double-buffered tile** from oxide-prims
      `oxide-kernels/src/ops/layer_parts.rs::flash_attn_tile` (measured ~0.9x
      on the 4090). This is the single biggest win and is mostly a copy:
  - [ ] 128 query rows / 8 warps per CTA (vs current 64 rows / 4 warps).
  - [ ] Double-buffered dynamic shared memory (two K + two V tiles, 68 KiB),
        with `set_max_dynamic_shared_memory_bytes` opt-in at module load
        (see oxide-prims `oxide-gpu/src/ops/attention.rs` + lib.rs runtime).
  - [ ] `cp.async.ca` staging with `commit_group` / `wait_group` pipelining
        (`cp_async_ca_zfill_16`) instead of the current synchronous smem copy.
- [ ] Match the C++ **per-arch tile selection** for hdim128
      (`flash_fwd_launch_template.h::run_mha_fwd_hdim128`): sm8x uses 128×32
      for non-causal (2 CTAs/SM at 48 KB) and 64×64 for causal; sm80 uses
      128×64. Pick tile at launch from `compute_capability` + causal.
- [ ] Benchmark against the C++ kernel on identical shapes (not just SDPA) and
      record a table in the README.

## 2. Split-KV / decode occupancy (fixes small-batch + KV-cache perf)

- [ ] Implement the **split-KV forward + combine** path
      (`flash_fwd_launch_template.h::run_flash_splitkv_fwd`,
      `combine_attn_seqk_parallel` in `flash_fwd_kernel.h`): partition the KV
      axis across CTAs, write partial (O, lse) per split, then a combine
      kernel reduces them. Without this we underfill the GPU whenever
      `B*H*(S/blockM)` < SM count (decode, small batch).
- [ ] Port the `num_splits_heuristic` (occupancy-vs-HBM tradeoff, ~line 300 of
      `flash_api.cpp`).
- [ ] Lift the current `B*H <= 65535` grid cap (grid.y limit) — either grid.z
      tiling or the split path removes it.

## 3. Shape / dtype coverage

- [ ] **bf16** inputs (C++ has fp16+bf16 for every config). Add a bf16
      `#[kernel]` instantiation; `mma.sync` fragment path is identical.
- [ ] **Arbitrary seqlen** (drop the `seq % 64 == 0` restriction): boundary
      masking on the final Q tile and final K tile, like the C++ `Is_even_MN`
      path. Needed for real inference (odd context lengths).
- [ ] **Other head dims**: 64, 96, 32, 192, 256. Each is a new compile-time
      `HEAD_DIM` instantiation + tile retune. Prioritize 64 (common) then 256.
      C++ dispatches via `HEADDIM_SWITCH`; we'd pick the kernel by shape in
      `src/lib.rs`.
- [ ] Head-size padding to a multiple of 8 (C++ rounds `head_size` up); decide
      whether to require callers pre-pad or handle it.

## 4. Attention features (each is caller-visible API surface)

- [ ] **MQA/GQA** — `num_heads_k < num_heads`, K/V head broadcast. Cheap and
      high-value (every modern Llama uses GQA). C++: `params.h_k`, head-ratio
      indexing in `flash_fwd_kernel.h`.
- [ ] **Sliding-window attention** (`window_size_left/right`). Extra masking
      band in the tile loop.
- [ ] **Softcap** (tanh logit capping, Gemma-2). One `tanh` in the score path.
- [ ] **ALiBi** slopes (`alibi.h`). Per-head bias added to scores.
- [ ] **Dropout** (philox RNG, `dropout.h`) — only needed if training fwd.
- [ ] **Variable-length / unpadded** batches (`cu_seqlens_q/k`, `mha_varlen_fwd`)
      — ragged batching for serving. Significant: changes the indexing model.

## 5. Backward pass (training) — large, separate effort

- [ ] `mha_bwd`: dQ/dK/dV. C++ is a whole second kernel family
      (`flash_bwd_*`, `flash_bwd_preprocess_kernel.h`, ~half the `.cu` files)
      plus the dot-do preprocessing pass. Only pursue if training is a goal;
      inference parity is items 1–4.

## 6. API / integration parity

- [~] Framework-neutral entry point — **done** via TVM FFI (DLPack, no torch
      link). C++ is torch-only (`TORCH_LIBRARY`). This is a deliberate
      *divergence*, not a gap; keep it.
- [ ] Return the **log-sum-exp** tensor alongside O (C++ returns `softmax_lse`)
      — required for the backward pass and for some serving stacks.
- [ ] Optional **out-tensor + custom scale** args to match `mha_fwd`'s full
      signature (`softmax_scale`, user-provided `out`).
- [ ] Decide `[B,S,H,D]` support: C++ native layout is `[B,S,H,D]`; we take
      `[B,H,S,D]`. Either accept strided views (like oxide-prims flash does)
      or document the transpose requirement.
- [ ] HF `kernels` packaging: build a `tvm-ffi{maj}{min}` variant dir +
      `metadata.json` so `kernels.get_local_kernel` resolves it (the installed
      `kernels` lib already understands tvm-ffi variants). Deferred until the
      kernel side above is settled.

## 7. Build / distribution

- [ ] Multi-arch: today we JIT one PTX at load. C++ ships per-arch SASS
      (sm80/86/89/90). Decide whether PTX-JIT is acceptable or precompile
      cubins per arch.
- [ ] Reproducible device build without the sibling `../cuda-oxide` path dep
      (vendor or pin), so the repo is buildable standalone.

---

### Suggested first sprint

1. Item 0 (test grid + C++ bit-exact harness) — you can't safely tune without it.
2. Item 1 (128-row cp.async port + per-arch tiles) — closes most of the perf gap.
3. Item 4 GQA + item 3 arbitrary-seqlen — unlocks real inference workloads.

Everything else is additive once those three land.
