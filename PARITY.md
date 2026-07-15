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

**Update (2026-07-14):** forward *feature* parity landed for **fp16 and bf16** /
headdim 128, with **arbitrary (non-64) seqlens**, and the **Python wrapper layer
was removed**: the tvm-ffi `fwd` op in Rust now implements the full reference
semantics itself — native `[B,S,H,D]` **strided views consumed zero-copy**,
**kernel-native GQA/MQA** (`kv_head = head / (H/Hk)`; no host broadcast),
arbitrary `softmax_scale`, causal / full / sliding-window masking, softcap,
ALiBi, `softmax_lse`, independent query/key lengths, and **all multiple-of-8
head dims ≤ 256** (six compiled buckets 32/64/96/128/192/256; non-bucket sizes
zero-filled in-kernel while staging — no host padding). Outputs are allocated
through the environment DLPack allocator (torch's caching allocator), so
`fwd` returns real framework tensors. `tvm-ffi-ext/` is a zero-logic
`fwd = ops.fwd` re-export (kernel-builder requires the dir to exist) — all
measured per-call copies (transpose/contiguous, `repeat_interleave`, `F.pad`)
are gone. All verified against **the precompiled reference binary**
(`tests/test_gold.py`). Remaining: varlen, backward, dropout. Items below
reflect this.

---

## 0. Correctness scaffolding (do first — everything below rides on it)

- [ ] Port a numeric reference test matrix into `tests/` that mirrors the C++
      test grid (`../kernels-community/flash-attn2/tests/`): sweep dtype ×
      headdim × seqlen (incl. non-multiples) × causal × MQA/GQA. Today
      `tests/test_flash_attn.py` only covers the happy path we support.
- [x] Gold cross-check against the **precompiled** reference kernel
      (`kernels-community/flash-attn2` via HF `kernels`, `tests/test_gold.py`).
      **Done** — all forward feature cases match the real binary to ~5e-6–1e-5.
- [ ] Wire a CI-able `make test` that runs the device build (nix) + pytest.

## 1. Performance to ~0.9x (highest value — the kernel already exists)

- [x] **Port the 128-row `cp.async` double-buffered tile** from oxide-prims
      `oxide-kernels/src/ops/layer_parts.rs::flash_attn_tile` (measured ~0.9x
      on the 4090).
  - [x] 128 query rows / 8 warps per CTA (vs previous 64 rows / 4 warps).
        **Done** (2026-07-14): the row-tile height is a `def_flash_core!`
        parameter; buckets ≥ 96 run 128 rows / 8 warps / 256 threads (Q staged
        through two 64-row smem tiles before the KV loop; K/V tile smem
        unchanged), d32/d64 keep 64 rows / 4 warps (their small smem footprint
        fits 2+ CTAs/SM at 128 threads — 128 rows measured *slower* there).
        Host picks grid/threads per bucket (`flash_block_rows`). Took hdim-128
        from ~0.58–0.63x to ~0.67–0.74x of the reference; d96 0.51→0.66x,
        d192 0.42→0.66x, d256 0.41→0.61x. Causal improved too (0.62→0.68x at
        s2048), so no causal-specific tile selection was needed. Remaining gap
        to ~0.9x: see the tile-selection item below; d192/d256 run at 255
        registers with some ptxas spill (pre-existing, per-warp pressure
        unchanged).
  - [x] Double-buffered dynamic shared memory (two K + two V tiles, 68 KiB),
        with the >48 KiB dynamic-smem opt-in at module load. **Done** (2026-07-14):
        kernel stages via `cp_async_ca_zfill_16` with `commit_group` /
        `wait_group 1` prefetch-ahead; host opts in via `cuFuncSetAttribute`
        (`CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`) and passes 68 KiB
        at launch. Kept the 64-row layout, so this captured only the
        latency-hiding half of the win.
  - [x] `cp.async.ca` staging with `commit_group` / `wait_group` pipelining
        (`cp_async_ca_zfill_16`) instead of the synchronous smem copy. **Done.**
- [x] **Sliding-window lower-bound tile skip** (2026-07-14): the KV loop now
      starts at `kv_start_tile` — the 64-key tile holding the Q tile's first
      row's left window bound (`q_row_base + off − window_left`, the loosest
      row) — mirroring the existing `kv_limit` upper bound, with the
      double-buffer priming and buffer parity keyed off the first processed
      tile. Fully-masked leading tiles contribute nothing (exp(−inf) = 0), so
      skipping them is exact; sliding window is now O(S·W) like the reference.
      Measured (4090, b2 h16 d128 f16): s4096 causal + `window_left=512` went
      ~1.78 ms → ~0.47 ms (0.17x → ~0.68x of the reference — the same ratio as
      the unwindowed cases). Gold-tested with an expanded window matrix
      (asymmetric bounds, wr-only, wl=0, sub-tile windows, tile-edge bounds,
      sq≠sk, odd seqlens, bf16, GQA+ALiBi combos).
- [x] **Per-tile mask/transform specialization** (2026-07-14): a warp-uniform
      per-tile `needs_mask` test (padding keys, or the tile straddles the
      right boundary for the Q tile's first row / the left boundary for its
      last) routes interior tiles to `score_elem_lean`, which elides the three
      mask comparisons per element; only the 1–2 boundary tiles per Q tile run
      the general `score_elem`. Small but real: s4096 full 2.19 → 2.13 ms,
      s2048 full 0.571 → 0.546 ms (~2–4%); causal within noise of the same
      gain; window case unchanged.
- [x] **Log2-domain softmax + micro-opt sweep** (2026-07-14): log2(e) is folded
      into the softmax scale (and ALiBi slope) once per CTA, the m/l running
      statistics live in the log2 domain, every exponential is a raw
      `ex2.approx` (one multiply per score element + per rescale saved), and
      the epilogue converts back (`lse = (m + lg2 l)·ln 2`) — exactly the
      reference's `softmax.h` fold. Measured (4090, interleaved A/B, min-of-6):
      −2.4–3.4% on every d128 case (full/causal/GQA/bf16/window), −6% at d64,
      neutral at d192/d256, +2.6% at d32 (stable but small; scheduling
      artifact — kept anyway, the fold is principled). Additionally d256 (whose
      `o_acc` partially spills: 255 regs + 1.2 KiB stack) skips the
      $nfo-deep accumulator rescale when both rows' running max is unchanged
      (`alpha == 1.0` exactly, since `ex2(0) = 1`): −7–9% at d256,
      compile-time folded away on the register-resident buckets where the same
      guard measured slower. Two candidates measured and REJECTED (documented
      in kernel comments): splitting K/V into separate `cp.async` commit
      groups so S=Q·Kᵀ waits only on K (~4% slower double-buffered — V already
      has a full tile of flight time; +2%/neutral single-buffered), and
      `.cg` L1-bypass K/V staging like the reference (+1% d128, +4–7%
      d192/d256 — unlike the C++ kernel we win from K/V L1 reuse across
      GQA/multi-CTA SM residents). Net: benchmark table 0.68–0.76x →
      0.70–0.79x.
- [~] Match the C++ **per-arch tile selection** for hdim128
      (`flash_fwd_launch_template.h::run_mha_fwd_hdim128`): sm8x uses 128×32
      for non-causal (2 CTAs/SM at 48 KB) and 64×64 for causal; sm80 uses
      128×64. Pick tile at launch from `compute_capability` + causal.
      **Mostly done** (2026-07-14): `def_flash_core!` gained two axes — KV-tile
      keys (`$keys`: 64/32) and stacked 16-row MMA row-fragments per warp
      (`$rfrags`: 1/2, each staged K/V fragment feeding both row-fragments'
      mmas) — and the host now picks the tile per (bucket, masking, grid) at
      launch (`flash_tile`). Shipped selections, all interleaved-A/B measured
      (4090, min-of-6×50):
      - **d192/d256 → 32-key tiles always** (128 rows / 8 warps): the halved
        tile double-buffers inside the smem budget where 64-key had to
        single-buffer, and the S/P live set halves — d192 255 regs + 624 B
        spill → 238 regs / 0 spill (+7%); d256 255 regs + 1104 B spill +
        1.2 KiB stack → 255 regs / 0 spill / 0 stack (**+35% full, +28%
        causal**; s2048 d256 1.44 → 1.07 ms, ~0.61 → ~0.85x of the reference).
      - **d96 non-causal, non-windowed, grid ≥ 2 CTAs/SM → 128×32 / 4 warps**
        (`$rfrags = 2`, the C++ sm86/89 non-causal shape): 26.6 KiB smem,
        255 regs / 0 spill at 128 threads → two CTAs per SM (2×128×255 regs
        fits the 64K register file exactly); +7% (0.71 → 0.77x). Small grids
        keep 8 warps: at 1 CTA/SM the 4-warp shape measured ~0.65x.
      - **d128 128×32 / 4 warps: implemented but NOT selected.** Its register
        set is structurally over budget — q_frag (2×8×4 = 64) + o_acc
        (2×16×4 = 128) + stats/pointers ≈ 232 before temporaries — so ptxas
        lands at 255 regs with ~0.5 KiB spill (~240 STL/LDL in the KV loop vs
        144 HMMA), and the spill traffic eats the co-residency win:
        break-even ±2% at large grids, 0.64x at 1-CTA/SM grids, measured
        against the restructured 64-key shape in the same build. The d256-style
        alpha==1 rescale skip made it worse (−5–9%). **Follow-up to actually
        win d128**: stage Q in smem like the C++ 48 KiB Q+K+V layout to free
        the 64 q_frag regs — requires an unpadded, XOR-swizzled Q layout
        (a padded one overshoots the 50 176 B/CTA that 2 CTAs/SM allow after
        the 1 KiB per-CTA reservation) and single-buffered K/V (cross-CTA
        overlap replaces the intra-CTA double buffer).
      Also landed while at it: P packed to 16-bit inside the softmax epilogue
      (halves P's live registers between softmax and P·V; +2% d128, +4% d64,
      part of the d256 win). Net vs the pre-item baseline: every benchmark
      case improved — d128 full/causal/gqa/bf16/window +1.5–2%, d64 +4.6%,
      d96 +7%, d192 +7%, d256 +28–35%.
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

- [x] **Independent query/key lengths** (`seqlen_q != seqlen_k`), with the
      `seqlen_k − seqlen_q` diagonal offset in the mask. **Done** — both
      directions tested (incl. the degenerate causal `sq>sk` empty-row case,
      which emits 0 / lse=+inf like flash).
- [x] **bf16** inputs (C++ has fp16+bf16 for every config). **Done** — a
      const-generic `flash_attn_core<const BF16>` with `flash_attn_fwd_bf16`
      `#[kernel]` and `cvt.rn.bf16x2.f32` / `mma...bf16` dispatch; host picks
      the entry by input dtype. Gold-verified (8 bf16 cases) to ~1e-4.
- [x] **Arbitrary seqlen** (drop the `seq % 64 == 0` restriction): boundary
      masking on the final Q tile and final K tile, like the C++ `Is_even_MN`
      path. **Done** — Q staging zero-pads rows ≥ seqlen_q, K/V staging
      zero-fills padding keys, epilogue guards o/lse writes. Gold-verified on
      odd lengths (200, 333, 1000, 130, 150, 100/250).
- [x] **Other head dims**: full parity with the reference's `HEADDIM_SWITCH`.
      **Done** — the `#[device]` core is monomorphized per head-dim *bucket* by
      `def_flash_core!` (head-dim consts + `#[unroll]` trip counts stay literals,
      so `q_frag`/`o_acc` never spill), one `#[kernel]` pair each. This build of
      the reference compiles exactly six buckets — **32, 64, 96, 128, 192, 256**
      (note: no 160/224; those round up) — and we compile all six. Host picks the
      entry by `q.shape()[2]` (`flash_smem_bytes` / `flash_kernel_name` in
      `src/lib.rs`); D ≤ 160 double-buffers K/V, 192/256 single-buffer (4-tile
      working set exceeds the 99 KiB smem budget). Arbitrary head sizes ≤ 256 are
      **rounded up to the next bucket and zero-padded** in the Python `fwd`
      (trailing zeros leave scores unchanged; the output is sliced back), exactly
      as the reference does. Gold-verified across all buckets and non-bucket dims
      (8/48/80/100/144/160/200/224) × f16 and bf16.
- [x] Head-size handling for non-bucket sizes: **in-kernel** — the real
      `head_size` is a runtime param; staging zero-fills columns ≥ `head_size`
      (a 16-byte `cp.async` chunk never straddles it since `head_size % 8 == 0`)
      and the epilogue skips storing the bucket tail. Like the C++ `mha_fwd`,
      `head_size % 8 != 0` raises (the reference's Python wrapper pads those;
      ours has no Python layer).

## 4. Attention features (each is caller-visible API surface)

- [x] **MQA/GQA** — `num_heads_k < num_heads`. **Done, kernel-native**: K/V
      rows are addressed through `kv_head = head / (H/Hk)` — no host-side
      broadcast, no 4x K/V traffic.
- [x] **Sliding-window attention** (`window_size_left/right`). **Done** — kernel
      mask uses `col ≥ row+1+(sk−sq)+wr` / `col < row+(sk−sq)−wl`, with flash's
      window normalization replicated in `fwd`.
- [x] **Softcap** (tanh logit capping, Gemma-2). **Done** — `tanh.approx.f32`
      with flash's `scale=softcap, tanh_scale=softmax_scale/softcap` fold.
- [x] **ALiBi** slopes (`alibi.h`). **Done** — pure-causal col-only `+slope·col`,
      else `−slope·|row+(sk−sq)−col|`; per-(b,h) slopes.
- [ ] **Dropout** (philox RNG, `dropout.h`) — only needed if training fwd.
      Currently rejected.
- [ ] **Variable-length / unpadded** batches (`cu_seqlens_q/k`, `mha_varlen_fwd`)
      — ragged batching for serving. Significant: changes the indexing model.
- [x] **`softmax_lse` output** (`[B,H,S]` f32 = `row_max_scaled + ln(sum)`).
      **Done.** Empty rows emit lse=+inf / out=0 like flash.
- [x] **Arbitrary `softmax_scale`** + `[B,S,H,D]` layout + `fwd` signature.
      **Done, zero-copy**: the kernel addresses Q/K/V through per-tensor
      batch/seq/head strides (head dim contiguous; 16B-aligned rows validated
      on the host).

## 5. Backward pass (training) — large, separate effort

- [ ] `mha_bwd`: dQ/dK/dV. C++ is a whole second kernel family
      (`flash_bwd_*`, `flash_bwd_preprocess_kernel.h`, ~half the `.cu` files)
      plus the dot-do preprocessing pass. Only pursue if training is a goal;
      inference parity is items 1–4.

## 6. API / integration parity

- [~] Framework-neutral entry point — **done** via TVM FFI (DLPack, no torch
      link). C++ is torch-only (`TORCH_LIBRARY`). This is a deliberate
      *divergence*, not a gap; keep it.
- [x] Return the **log-sum-exp** tensor alongside O — **done**: `fwd` returns
      `[out, softmax_lse]` as an `ffi.Array`; both are allocated through the
      environment DLPack allocator (`TVMFFIEnvTensorAlloc` → the calling
      framework's allocator), so they come back as first-class torch tensors.
- [ ] Optional user-provided **out** tensor to match `mha_fwd`'s full
      signature (`softmax_scale` is done).
- [x] `[B,S,H,D]` support — **done**: the op accepts **strided views** of the
      C++-native `[B,S,H,D]` layout zero-copy (any batch/seq/head strides;
      head dim contiguous, strides multiples of 8 elements, 16B-aligned base).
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
