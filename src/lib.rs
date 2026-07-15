// SPDX-License-Identifier: Apache-2.0

//! Flash-attention 2 forward (cuda-oxide) behind the stable TVM FFI ABI.
//!
//! The device kernel lives in `kernels/` (a cuda-oxide device crate) and is
//! compiled to PTX by `cargo oxide build`; this crate embeds that PTX, loads
//! it lazily onto the tensor's CUDA device, and exports one tvm-ffi function
//! implementing the Dao-AILab flash-attn2 `fwd` semantics end to end — no
//! Python logic anywhere:
//!
//! ```text
//! fwd(q, k, v, alibi_slopes, softmax_scale, is_causal,
//!     window_size_left, window_size_right, softcap) -> [out, softmax_lse]
//! ```
//!
//! Arguments (positional — the TVM FFI ABI has no keywords):
//! - `q`: f16/bf16 CUDA `[B, seqlen_q, H, D]`; `k`, `v`: same dtype
//!   `[B, seqlen_k, Hk, D]` with `H % Hk == 0` (GQA/MQA is kernel-native).
//!   Tensors may be **strided views** (any batch/seq/head strides); only the
//!   head dim must be contiguous. `D` is any multiple of 8 up to 256 (the
//!   kernel runs the enclosing compiled bucket of 32/64/96/128/192/256 and
//!   zero-fills the tail in-kernel — no host padding). `cp.async` staging
//!   requires 16-byte rows: base pointers 16B-aligned and strides multiples
//!   of 8 elements (violations raise `ValueError`).
//! - `alibi_slopes`: `None`, or f32 CUDA contiguous `[H]` or `[B, H]`.
//! - `softmax_scale`: float or `None` (defaults to `1/sqrt(D)`).
//! - `is_causal`: bool; `window_size_left`/`window_size_right`: int (−1 =
//!   unbounded), normalized exactly like flash's `set_params_fprop`.
//! - `softcap`: float, 0 disables (fold: `scale=softcap`,
//!   `tanh_scale=softmax_scale/softcap`).
//!
//! Returns `[out, softmax_lse]` — `out` is `[B, seqlen_q, H, D]` in q's dtype,
//! `softmax_lse` is `[B, H, seqlen_q]` f32. Both are allocated through the
//! **environment DLPack allocator** (`TVMFFIEnvTensorAlloc`), i.e. through the
//! calling framework's allocator (torch's caching allocator when called from
//! torch), so they come back as first-class framework tensors on the right
//! device. The kernel launches on the caller's current stream
//! (`TVMFFIEnvGetStream`) and returns without syncing. Contract violations
//! raise `ValueError`/`TypeError` through the FFI.

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};

use cuda_core::{CudaContext, CudaFunction, CudaModule, IntoResult, launch_kernel, sys};
use tvm_ffi::any::TryFromTemp;
use tvm_ffi::error::{Error, ErrorKind, RUNTIME_ERROR, Result, TYPE_ERROR, VALUE_ERROR};
use tvm_ffi::{Any, AnyCompatible, AnyView, Function, Tensor};
use tvm_ffi_sys::dlpack::{DLDataType, DLDataTypeCode, DLDevice, DLDeviceType, DLTensor};
use tvm_ffi_sys::{
    TVMFFIAny, TVMFFIAnyDataUnion, TVMFFIEnvGetStream, TVMFFIObjectHandle, TVMFFITypeIndex,
};

/// Head-dim buckets the kernel is compiled for (one `#[kernel]` pair each in
/// `kernels/src/main.rs`) — the same set as Dao-AILab's `HEADDIM_SWITCH`. Must
/// stay in sync with that list. Any multiple-of-8 head size ≤ 256 runs in the
/// next bucket up; the kernel zero-fills the tail columns while staging.
const HEAD_DIMS: [i64; 6] = [32, 64, 96, 128, 192, 256];
/// CTA tile shape selected per (head-dim bucket, masking): query rows per CTA
/// (the grid.x tile height), threads per CTA, keys per KV tile, and whether it
/// is a `_k32` kernel variant. Must match the `def_flash_core!` instantiations
/// in `kernels/src/main.rs` (`threads = rows * 2 / rfrags`).
#[derive(Clone, Copy)]
struct Tile {
    rows: i64,
    threads: u32,
    keys: usize,
    k32: bool,
}

/// Buckets that compile a `_k32` (32-key tile) variant.
const K32_BUCKETS: [i64; 4] = [96, 128, 192, 256];

/// The default (64-key) tile shape for a bucket: 128 rows / 8 warps for
/// buckets ≥ 96, 64 rows / 4 warps for d32/d64 (their small smem footprint
/// fits 2+ CTAs/SM at 128 threads — measured faster on sm_89).
fn default_tile(bucket: i64) -> Tile {
    let rows = if bucket <= 64 { 64 } else { 128 };
    Tile {
        rows,
        threads: (rows * 2) as u32,
        keys: 64,
        k32: false,
    }
}

/// The `_k32` (32-key tile) shape for a bucket: d96/d128 run 128 rows /
/// 4 warps (two stacked 16-row row-fragments per warp — the C++ sm86/89
/// non-causal shape, 2 CTAs/SM); d192/d256 keep 128 rows / 8 warps but halve
/// the KV tile so the 4-tile working set double-buffers within the smem
/// budget (their 64-key shapes must single-buffer).
fn k32_tile(bucket: i64) -> Tile {
    let threads = if bucket <= 128 { 128 } else { 256 };
    Tile {
        rows: 128,
        threads,
        keys: 32,
        k32: true,
    }
}

/// Per-(bucket, masking) tile selection, mirroring the C++ sm86/89 policy
/// (`run_mha_fwd_hdim128`): non-causal, non-windowed (`masked == false`)
/// d96 runs the 128×32 / 4-warp tile, whose ~27 KiB smem working set and
/// ≤ 255 regs at 128 threads let TWO CTAs co-reside per SM; causal / windowed
/// launches keep the default shape (the KV-loop bounds already halve their
/// work per CTA, and the 8-warp tile measured faster there). d192/d256 always
/// run their (8-warp) 32-key shape: double-buffered staging and half the live
/// S/P registers measured faster across the board. d128's 4-warp 32-key shape
/// measured break-even at best (255 regs with spill; see PARITY.md), so d128
/// keeps the 64-key tile.
/// `ctas` is the launch's total CTA count and `sm_count` the device's SM
/// count: the 4-warp d96 shape also needs a grid that actually reaches
/// 2 CTAs/SM (at small grids every SM gets a single CTA either way, and 4
/// warps hide less latency than 8 — measured ~0.65x at 1 CTA/SM grids).
fn flash_tile(bucket: i64, masked: bool, ctas: i64, sm_count: i64) -> Tile {
    match bucket {
        96 if !masked && ctas >= 2 * sm_count => k32_tile(bucket),
        192 | 256 => k32_tile(bucket),
        _ => default_tile(bucket),
    }
}
/// `gridDim.y` carries `batch * heads` and is architecturally capped at 65535.
const MAX_BH: i64 = 65535;
/// Max dynamic shared memory per block on sm_8x/9x (99 KiB): the kernel
/// double-buffers K/V (4 tiles) when its working set fits this, else
/// single-buffers (2 tiles). Must match `SMEM_BUDGET` in `kernels/src/main.rs`.
const SMEM_BUDGET: usize = 101_376;
/// Shared-memory row padding (u32) — must match `SMEM_PAD_U32` in the kernel.
const SMEM_PAD_U32: usize = 4;

/// Dynamic shared memory (bytes) the kernel launch must request for a head-dim
/// `bucket` and tile shape: `nbuf` tiles of `keys rows × (bucket/2 + pad) u32
/// × 4 B`, where `nbuf` is 4 (double-buffered) when that fits `SMEM_BUDGET`,
/// else 2. The kernel also stages Q through the same buffers before the KV
/// loop (`tile.rows × (bucket/2 + pad) u32 × 4 B`), which every compiled shape
/// fits exactly or under — asserted here.
fn flash_smem_bytes(bucket: i64, tile: Tile) -> u32 {
    let stride = (bucket / 2) as usize + SMEM_PAD_U32;
    let tile_bytes = tile.keys * stride * 4;
    let nbuf = if 4 * tile_bytes <= SMEM_BUDGET { 4 } else { 2 };
    let total = nbuf * tile_bytes;
    debug_assert!(
        total >= tile.rows as usize * stride * 4,
        "Q staging exceeds K/V smem"
    );
    total as u32
}

/// Device-kernel symbol for a head-dim bucket / tile shape / dtype:
/// `flash_attn_fwd_d{D}[_k32][_bf16]`.
fn flash_kernel_name(bucket: i64, k32: bool, bf16: bool) -> String {
    format!(
        "flash_attn_fwd_d{bucket}{}{}",
        if k32 { "_k32" } else { "" },
        if bf16 { "_bf16" } else { "" }
    )
}

/// PTX for the kernel, produced by the `kernels` device crate.
const KERNELS_PTX: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels-ptx/flash_attn2_kernels.ptx"
));

// Environment tensor allocation from libtvm_ffi (apache-tvm-ffi 0.1.12). The
// tvm-ffi-sys 0.1.0-alpha.0 crate predates this API (it declares the removed
// `TVMFFIEnvGetTensorAllocator`), so bind the current symbol directly.
// Allocates `prototype` (dtype/ndim/shape/device; strides ignored → compact
// row-major) through the DLPack allocator installed by the calling framework
// (e.g. torch's caching allocator) and returns an owned `ffi.Tensor` handle.
unsafe extern "C" {
    fn TVMFFIEnvTensorAlloc(prototype: *mut DLTensor, out: *mut TVMFFIObjectHandle) -> i32;
}

/// Transfer ownership of an owned `Any` into a raw `TVMFFIAny` for the FFI
/// return slot. NOT `Any::into_raw_ffi_any`: in tvm-ffi 0.1.0-alpha.0 that
/// function copies the (Copy) payload and then still runs `Any`'s destructor,
/// dec-ref'ing — and typically freeing — the object being returned. Copy the
/// payload and forget the wrapper instead.
unsafe fn any_into_raw_owned(mut value: Any) -> TVMFFIAny {
    let raw = unsafe { *Any::as_data_ptr(&mut value) };
    std::mem::forget(value);
    raw
}

fn err(kind: ErrorKind<'_>, msg: &str) -> Error {
    Error::new(kind, msg, "")
}

struct Runtime {
    ctx: Arc<CudaContext>,
    _module: Arc<CudaModule>,
    /// One loaded function per (head_dim bucket, is_k32_tile, is_bf16).
    fns: HashMap<(i64, bool, bool), CudaFunction>,
    /// Device SM count (tile selection needs it to judge grid occupancy).
    sm_count: i64,
}

fn runtime(device: i32) -> Result<&'static Runtime> {
    static RUNTIMES: OnceLock<Mutex<HashMap<i32, &'static Runtime>>> = OnceLock::new();
    let mut map = RUNTIMES
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap();
    if let Some(rt) = map.get(&device) {
        return Ok(rt);
    }
    let ctx = CudaContext::new(device as usize).map_err(|e| {
        err(
            RUNTIME_ERROR,
            &format!("cuda context (device {device}): {e:?}"),
        )
    })?;
    let module = ctx
        .load_module_from_ptx_src(KERNELS_PTX)
        .map_err(|e| err(RUNTIME_ERROR, &format!("load kernels PTX: {e:?}")))?;
    // Load a flash kernel and opt it into >48 KiB dynamic shared memory (the
    // K/V buffers). The `CudaFunction` wrapper for this is `pub(crate)` in the
    // pinned cuda-core rev, so drive the driver attribute directly.
    let load_flash = |name: &str, smem: u32| -> Result<CudaFunction> {
        let f = module
            .load_function(name)
            .map_err(|e| err(RUNTIME_ERROR, &format!("{name}: {e:?}")))?;
        unsafe {
            sys::cuFuncSetAttribute(
                f.cu_function(),
                sys::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                smem as i32,
            )
            .result()
        }
        .map_err(|e| err(RUNTIME_ERROR, &format!("{name} smem opt-in: {e:?}")))?;
        Ok(f)
    };
    let mut fns = HashMap::new();
    for &hd in &HEAD_DIMS {
        for &k32 in &[false, true] {
            if k32 && !K32_BUCKETS.contains(&hd) {
                continue;
            }
            // The two tile shapes need different smem opt-ins.
            let tile = if k32 { k32_tile(hd) } else { default_tile(hd) };
            let smem = flash_smem_bytes(hd, tile);
            for &bf16 in &[false, true] {
                let f = load_flash(&flash_kernel_name(hd, k32, bf16), smem)?;
                fns.insert((hd, k32, bf16), f);
            }
        }
    }
    let sm_count =
        ctx.multiprocessor_count()
            .map_err(|e| err(RUNTIME_ERROR, &format!("query SM count: {e:?}")))? as i64;
    let rt: &'static Runtime = Box::leak(Box::new(Runtime {
        ctx,
        _module: module,
        fns,
        sm_count,
    }));
    map.insert(device, rt);
    Ok(rt)
}

/// Allocate a compact row-major tensor through the environment's DLPack
/// allocator (the calling framework's allocator — torch's caching allocator
/// when invoked from torch, on the caller's device and stream).
fn alloc_tensor(shape: &[i64], dtype: DLDataType, device: DLDevice) -> Result<Tensor> {
    let mut shape_vec: Vec<i64> = shape.to_vec();
    let mut proto = DLTensor {
        data: ptr::null_mut(),
        device,
        ndim: shape_vec.len() as i32,
        dtype,
        shape: shape_vec.as_mut_ptr(),
        strides: ptr::null_mut(),
        byte_offset: 0,
    };
    let mut handle: TVMFFIObjectHandle = ptr::null_mut();
    let ret = unsafe { TVMFFIEnvTensorAlloc(&mut proto, &mut handle) };
    if ret != 0 {
        return Err(Error::from_raised());
    }
    // `handle` is an owned `ffi.Tensor`; wrap it in an owned Any (which will
    // release it) and take a strong `Tensor` reference out of it.
    let any = unsafe {
        Any::from_raw_ffi_any(TVMFFIAny {
            type_index: TVMFFITypeIndex::kTVMFFITensor as i32,
            small_str_len: 0,
            data_union: TVMFFIAnyDataUnion {
                v_obj: handle.cast(),
            },
        })
    };
    any.try_as::<Tensor>().ok_or_else(|| {
        err(
            RUNTIME_ERROR,
            "environment tensor allocator returned a non-tensor",
        )
    })
}

/// Convert positional argument `i` with a caller-grade error message.
fn arg<T: AnyCompatible>(args: &[AnyView], i: usize, name: &str) -> Result<T> {
    TryFromTemp::<T>::try_from(args[i])
        .map(TryFromTemp::into_value)
        .map_err(|e| {
            err(
                TYPE_ERROR,
                &format!("fwd argument '{name}' (#{i}): {}", e.message()),
            )
        })
}

/// Per-tensor global strides for the kernel, in u32 units (element pairs).
#[derive(Clone, Copy)]
struct Strides {
    batch: u32,
    seq: u32,
    head: u32,
}

/// Validate one of q/k/v: CUDA, f16/bf16, 4-D `[B, S, H, D]`, head dim
/// contiguous, rows 16-byte aligned (base pointer 16B-aligned, batch/seq/head
/// strides multiples of 8 elements — the `cp.async` staging granularity).
/// Returns (is_bf16, strides in u32 units). Dims of extent 1 contribute
/// stride 0 (their stored stride is meaningless and may be arbitrary).
fn check_qkv(name: &str, t: &Tensor) -> Result<(bool, Strides)> {
    if t.device().device_type != DLDeviceType::kDLCUDA {
        return Err(err(TYPE_ERROR, &format!("{name} must be a CUDA tensor")));
    }
    let dt = t.dtype();
    let is_f16 = dt.code == DLDataTypeCode::kDLFloat as u8 && dt.bits == 16 && dt.lanes == 1;
    let is_bf16 = dt.code == DLDataTypeCode::kDLBfloat as u8 && dt.bits == 16 && dt.lanes == 1;
    if !is_f16 && !is_bf16 {
        return Err(err(
            TYPE_ERROR,
            &format!("{name} must be float16 or bfloat16"),
        ));
    }
    if t.ndim() != 4 {
        return Err(err(
            VALUE_ERROR,
            &format!("{name} must be 4-D [B, S, H, D]"),
        ));
    }
    let shape = t.shape();
    let strides = t.strides();
    if shape[3] > 1 && strides[3] != 1 {
        return Err(err(
            VALUE_ERROR,
            &format!(
                "{name} head dim must be contiguous (last-dim stride 1, got {})",
                strides[3]
            ),
        ));
    }
    if (t.data_ptr() as u64) % 16 != 0 {
        return Err(err(
            VALUE_ERROR,
            &format!("{name} data pointer must be 16-byte aligned"),
        ));
    }
    let mut s = [0u32; 3];
    for i in 0..3 {
        if shape[i] <= 1 {
            continue; // stride never multiplied by a nonzero index
        }
        let st = strides[i];
        if st < 0 || st % 8 != 0 {
            return Err(err(
                VALUE_ERROR,
                &format!(
                    "{name} stride for dim {i} must be a non-negative multiple of 8 elements \
                     (16-byte rows for cp.async), got {st}"
                ),
            ));
        }
        let st_u32 = st / 2; // elements -> u32 pairs
        if st_u32 > u32::MAX as i64 {
            return Err(err(
                VALUE_ERROR,
                &format!("{name} stride for dim {i} too large"),
            ));
        }
        s[i] = st_u32 as u32;
    }
    Ok((
        is_bf16,
        Strides {
            batch: s[0],
            seq: s[1],
            head: s[2],
        },
    ))
}

/// The flash-attn2 `fwd` — see the module docs for the full contract.
fn fwd(args: &[AnyView]) -> Result<Any> {
    if args.len() != 9 {
        return Err(err(
            VALUE_ERROR,
            &format!(
                "fwd expects 9 positional arguments (q, k, v, alibi_slopes, softmax_scale, \
                 is_causal, window_size_left, window_size_right, softcap), got {}",
                args.len()
            ),
        ));
    }
    let q: Tensor = arg(args, 0, "q")?;
    let k: Tensor = arg(args, 1, "k")?;
    let v: Tensor = arg(args, 2, "v")?;
    let alibi: Option<Tensor> = arg(args, 3, "alibi_slopes")?;
    let softmax_scale: Option<f64> = arg(args, 4, "softmax_scale")?;
    let is_causal: bool = arg(args, 5, "is_causal")?;
    let window_size_left: i64 = arg(args, 6, "window_size_left")?;
    let window_size_right: i64 = arg(args, 7, "window_size_right")?;
    let softcap: f64 = arg(args, 8, "softcap")?;

    let (q_bf16, q_str) = check_qkv("q", &q)?;
    let (k_bf16, k_str) = check_qkv("k", &k)?;
    let (v_bf16, v_str) = check_qkv("v", &v)?;
    if k_bf16 != q_bf16 || v_bf16 != q_bf16 {
        return Err(err(
            TYPE_ERROR,
            "q, k, v must share dtype (all f16 or all bf16)",
        ));
    }
    let is_bf16 = q_bf16;

    let b = q.shape()[0];
    let seqlen_q = q.shape()[1];
    let h = q.shape()[2];
    let d = q.shape()[3];
    let seqlen_k = k.shape()[1];
    let hk = k.shape()[2];
    if k.shape()[0] != b || k.shape()[3] != d {
        return Err(err(
            VALUE_ERROR,
            "k must be [B, Sk, Hk, D] with q's batch and head dim",
        ));
    }
    if v.shape() != k.shape() {
        return Err(err(VALUE_ERROR, "v must have k's shape [B, Sk, Hk, D]"));
    }
    if seqlen_q <= 0 || seqlen_k <= 0 {
        return Err(err(
            VALUE_ERROR,
            &format!("seqlens must be positive, got q={seqlen_q}, k={seqlen_k}"),
        ));
    }
    if d > HEAD_DIMS[HEAD_DIMS.len() - 1] {
        return Err(err(
            VALUE_ERROR,
            &format!(
                "head dim must be <= {}, got {d}",
                HEAD_DIMS[HEAD_DIMS.len() - 1]
            ),
        ));
    }
    if d < 8 || d % 8 != 0 {
        return Err(err(
            VALUE_ERROR,
            &format!("head_size must be a positive multiple of 8 (like the reference), got {d}"),
        ));
    }
    if hk <= 0 || h % hk != 0 {
        return Err(err(
            VALUE_ERROR,
            &format!("num_heads ({h}) must be a multiple of num_heads_k ({hk})"),
        ));
    }
    let bh = b * h;
    if bh <= 0 || bh > MAX_BH {
        return Err(err(
            VALUE_ERROR,
            &format!("batch*heads must be in 1..={MAX_BH}, got {bh}"),
        ));
    }
    let device = q.device();
    for (name, t) in [("k", &k), ("v", &v)] {
        if t.device().device_id != device.device_id {
            return Err(err(
                VALUE_ERROR,
                &format!("{name} must be on the same device as q"),
            ));
        }
    }

    // ALiBi slopes: f32 CUDA contiguous, [H] (alibi_bs = 0, broadcast over
    // batch) or [B, H] (alibi_bs = H) — the layouts flash accepts.
    let (has_alibi, alibi_data, alibi_numel, alibi_bs) = match &alibi {
        Some(t) => {
            let dt = t.dtype();
            if t.device().device_type != DLDeviceType::kDLCUDA
                || t.device().device_id != device.device_id
            {
                return Err(err(
                    TYPE_ERROR,
                    "alibi_slopes must be a CUDA tensor on q's device",
                ));
            }
            if dt.code != DLDataTypeCode::kDLFloat as u8 || dt.bits != 32 || dt.lanes != 1 {
                return Err(err(TYPE_ERROR, "alibi_slopes must be float32"));
            }
            if !t.is_contiguous() {
                return Err(err(VALUE_ERROR, "alibi_slopes must be contiguous"));
            }
            let bs = match *t.shape() {
                [n] if n == h => 0i64,
                [bb, n] if bb == b && n == h => h,
                _ => {
                    return Err(err(
                        VALUE_ERROR,
                        &format!("alibi_slopes must be [{h}] or [{b}, {h}]"),
                    ));
                }
            };
            (1u32, t.data_ptr() as u64, t.numel() as u64, bs as u32)
        }
        None => (0u32, q.data_ptr() as u64, 0u64, 0u32), // dummy ptr, never read
    };

    // Scalar config: softmax scale defaults to 1/sqrt(head dim); softcap folds
    // to (scale = softcap, tanh_scale = softmax_scale/softcap); windows are
    // normalized exactly like flash's set_params_fprop.
    let scale = softmax_scale.unwrap_or(1.0 / (d as f64).sqrt());
    let (scale_eff, tanh_scale) = if softcap > 0.0 {
        (softcap, scale / softcap)
    } else {
        (scale, 0.0)
    };
    let mut wl = window_size_left;
    let mut wr = window_size_right;
    if wl >= seqlen_k {
        wl = -1;
    }
    if wr >= seqlen_k {
        wr = -1;
    }
    if is_causal {
        wr = 0;
    }
    let alibi_causal = (wl < 0 && wr == 0) as u32;
    // A bound on one side leaves the other unbounded but expressed as seqlen_k,
    // which the kernel's mask treats as "never triggers" — i.e. unbounded.
    if wl < 0 && wr >= 0 {
        wl = seqlen_k;
    }
    if wl >= 0 && wr < 0 {
        wr = seqlen_k;
    }

    // Outputs through the environment (framework) allocator: out in q's dtype
    // [B, Sq, H, D] (the real head size — the kernel skips the bucket tail),
    // lse f32 [B, H, Sq].
    let out = alloc_tensor(&[b, seqlen_q, h, d], q.dtype(), device)?;
    let lse = alloc_tensor(
        &[b, h, seqlen_q],
        DLDataType::new(DLDataTypeCode::kDLFloat, 32, 1),
        device,
    )?;

    let bucket = *HEAD_DIMS.iter().find(|&&x| x >= d).unwrap();
    let rt = runtime(device.device_id)?;
    // Tile selection: a launch is "masked" when any window/causal bound is
    // active after normalization (both `wl` and `wr` are set together above,
    // so testing one side suffices — but test both for clarity). ALiBi and
    // softcap don't mask, so they don't affect the shape choice. The CTA count
    // is computed at the 128-row tile height every shape ≥ 96 uses (d32/d64
    // ignore it).
    let ctas_128 = ((seqlen_q + 127) / 128) * bh;
    let tile = flash_tile(bucket, wl >= 0 || wr >= 0, ctas_128, rt.sm_count);
    let stream = unsafe { TVMFFIEnvGetStream(DLDeviceType::kDLCUDA as i32, device.device_id) };

    // Kernel ABI: each slice is (ptr, len in u32/f32 elements); then the scalar
    // config. Slice lens are the reachable extent under the given strides.
    let hs_u32 = (d / 2) as u64;
    let extent = |shape: &[i64], s: &Strides| -> u64 {
        (shape[0] - 1) as u64 * s.batch as u64
            + (shape[1] - 1) as u64 * s.seq as u64
            + (shape[2] - 1) as u64 * s.head as u64
            + hs_u32
    };
    let mut q_ptr = q.data_ptr() as u64;
    let mut q_len = extent(q.shape(), &q_str);
    let mut k_ptr = k.data_ptr() as u64;
    let mut k_len = extent(k.shape(), &k_str);
    let mut v_ptr = v.data_ptr() as u64;
    let mut v_len = extent(v.shape(), &v_str);
    let mut o_ptr = out.data_ptr() as u64;
    let mut o_len = (b * seqlen_q * h) as u64 * hs_u32;
    let mut lse_ptr = lse.data_ptr() as u64;
    let mut lse_len = (b * h * seqlen_q) as u64;
    let mut alibi_ptr = alibi_data;
    let mut alibi_len = alibi_numel;
    let mut scale_eff = scale_eff as f32;
    let mut tanh_scale = tanh_scale as f32;
    let mut window_left = wl as i32;
    let mut window_right = wr as i32;
    let mut seqlen_q_u = seqlen_q as u32;
    let mut seqlen_k_u = seqlen_k as u32;
    let mut has_alibi = has_alibi;
    let mut alibi_causal = alibi_causal;
    let mut h_u = h as u32;
    let mut gqa = (h / hk) as u32;
    let mut hs_u32_u = hs_u32 as u32;
    let mut q_bs = q_str.batch;
    let mut q_ss = q_str.seq;
    let mut q_hs = q_str.head;
    let mut k_bs = k_str.batch;
    let mut k_ss = k_str.seq;
    let mut k_hs = k_str.head;
    let mut v_bs = v_str.batch;
    let mut v_ss = v_str.seq;
    let mut v_hs = v_str.head;
    let mut alibi_bs = alibi_bs;

    let mut kparams = [
        (&mut q_ptr as *mut u64).cast::<c_void>(),
        (&mut q_len as *mut u64).cast(),
        (&mut k_ptr as *mut u64).cast(),
        (&mut k_len as *mut u64).cast(),
        (&mut v_ptr as *mut u64).cast(),
        (&mut v_len as *mut u64).cast(),
        (&mut o_ptr as *mut u64).cast(),
        (&mut o_len as *mut u64).cast(),
        (&mut lse_ptr as *mut u64).cast(),
        (&mut lse_len as *mut u64).cast(),
        (&mut alibi_ptr as *mut u64).cast(),
        (&mut alibi_len as *mut u64).cast(),
        (&mut scale_eff as *mut f32).cast(),
        (&mut tanh_scale as *mut f32).cast(),
        (&mut window_left as *mut i32).cast(),
        (&mut window_right as *mut i32).cast(),
        (&mut seqlen_q_u as *mut u32).cast(),
        (&mut seqlen_k_u as *mut u32).cast(),
        (&mut has_alibi as *mut u32).cast(),
        (&mut alibi_causal as *mut u32).cast(),
        (&mut h_u as *mut u32).cast(),
        (&mut gqa as *mut u32).cast(),
        (&mut hs_u32_u as *mut u32).cast(),
        (&mut q_bs as *mut u32).cast(),
        (&mut q_ss as *mut u32).cast(),
        (&mut q_hs as *mut u32).cast(),
        (&mut k_bs as *mut u32).cast(),
        (&mut k_ss as *mut u32).cast(),
        (&mut k_hs as *mut u32).cast(),
        (&mut v_bs as *mut u32).cast(),
        (&mut v_ss as *mut u32).cast(),
        (&mut v_hs as *mut u32).cast(),
        (&mut alibi_bs as *mut u32).cast(),
    ];

    let flash_fn = rt.fns.get(&(bucket, tile.k32, is_bf16)).ok_or_else(|| {
        err(
            RUNTIME_ERROR,
            &format!(
                "no kernel for bucket {bucket} k32={} bf16={is_bf16}",
                tile.k32
            ),
        )
    })?;
    rt.ctx
        .bind_to_thread()
        .map_err(|e| err(RUNTIME_ERROR, &format!("bind context: {e:?}")))?;
    unsafe {
        launch_kernel(
            flash_fn.cu_function(),
            (
                ((seqlen_q + tile.rows - 1) / tile.rows) as u32,
                bh as u32,
                1,
            ),
            (tile.threads, 1, 1),
            flash_smem_bytes(bucket, tile),
            stream.cast(),
            &mut kparams,
        )
    }
    .map_err(|e| err(RUNTIME_ERROR, &format!("launch flash_attn fwd: {e:?}")))?;

    // Return [out, softmax_lse] as an ffi.Array (a sequence on the Python side).
    let make_array = Function::get_global("ffi.Array")?;
    make_array.call_packed(&[AnyView::from(&out), AnyView::from(&lse)])
}

/// TVM FFI ABI entry point (`tvm_ffi.load_module(...).fwd`).
///
/// Hand-written packed call: the typed `AsPackedCallable` helpers stop at 8
/// arguments and `fwd` takes 9, and the symbol must be unmangled for `dlsym`.
///
/// # Safety
/// Called by the tvm-ffi runtime with `num_args` valid `TVMFFIAny` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __tvm_ffi_fwd(
    _handle: *mut c_void,
    args: *const tvm_ffi_sys::TVMFFIAny,
    num_args: i32,
    result: *mut tvm_ffi_sys::TVMFFIAny,
) -> i32 {
    let packed = unsafe { std::slice::from_raw_parts(args as *const AnyView, num_args as usize) };
    match fwd(packed) {
        Ok(value) => {
            unsafe { *result = any_into_raw_owned(value) };
            0
        }
        Err(error) => {
            Error::set_raised(&error);
            -1
        }
    }
}
