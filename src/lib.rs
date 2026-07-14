// SPDX-License-Identifier: Apache-2.0

//! Flash-attention 2 forward (cuda-oxide) behind the stable TVM FFI ABI.
//!
//! The device kernel lives in `kernels/` (a cuda-oxide device crate) and is
//! compiled to PTX by `cargo oxide build`; this crate embeds that PTX, loads
//! it lazily onto the tensor's CUDA device, and exports one tvm-ffi function:
//!
//! ```text
//! flash_attn_fwd(q, k, v, o, lse, alibi, params)
//! ```
//!
//! This is the low-level primitive; the reference-compatible `fwd(...)` with
//! `[B, S, H, D]` layout, GQA, and keyword defaults lives in the Python
//! wrapper (`python/flash_attn2_oxide`), mirroring how the C++ flash-attn2
//! pairs a thin `fwd` over the raw kernel.
//!
//! Primitive contract — all tensors on one CUDA device, zero-copy DLPack:
//! - `q`, `o`: f16 `[bh, seqlen_q, 128]` contiguous (`bh = batch*heads`).
//! - `k`, `v`: f16 `[bh, seqlen_k, 128]` contiguous.
//! - `lse`: f32 `[bh, seqlen_q]` contiguous — the `softmax_lse` output.
//! - `alibi`: f32 `[bh]` per-(batch,head) slopes (a length-1 dummy when unused).
//! - `params`: **CPU** f64 `[scale, tanh_scale, window_left, window_right,
//!   has_alibi, alibi_causal]` — the scalar config, read on the host.
//!
//! `seqlen_q`/`seqlen_k` must be multiples of 64. The launch lands on the
//! caller's current stream (`TVMFFIEnvGetStream`) and returns without syncing.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

use cuda_core::{CudaContext, CudaFunction, CudaModule, IntoResult, launch_kernel, sys};
use tvm_ffi::Tensor;
use tvm_ffi::error::{Error, ErrorKind, RUNTIME_ERROR, Result, TYPE_ERROR, VALUE_ERROR};
use tvm_ffi_sys::TVMFFIEnvGetStream;
use tvm_ffi_sys::dlpack::{DLDataTypeCode, DLDeviceType};

/// Head dimension the kernel is compiled for. Must match `kernels/src/main.rs`.
const HEAD_DIM: i64 = 128;
/// Query/key lengths must be multiples of this (the KV tile / Q-tile height).
const BLOCK: i64 = 64;
/// `gridDim.y` carries `batch * heads` and is architecturally capped at 65535.
const MAX_BH: i64 = 65535;
/// Dynamic shared memory the kernel needs: two K tiles + two V tiles, each
/// 64 rows × 68 u32 × 4 bytes = 17 408 B. 4 × 17 408 = 69 632 B (68 KiB).
const FLASH_SMEM_BYTES: u32 = 4 * 64 * 68 * 4;

/// PTX for the kernel, produced by the `kernels` device crate.
const KERNELS_PTX: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels-ptx/flash_attn2_kernels.ptx"
));

fn err(kind: ErrorKind<'_>, msg: &str) -> Error {
    Error::new(kind, msg, "")
}

struct Runtime {
    ctx: Arc<CudaContext>,
    _module: Arc<CudaModule>,
    flash_fn: CudaFunction,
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
    let ctx = CudaContext::new(device as usize)
        .map_err(|e| err(RUNTIME_ERROR, &format!("cuda context (device {device}): {e:?}")))?;
    let module = ctx
        .load_module_from_ptx_src(KERNELS_PTX)
        .map_err(|e| err(RUNTIME_ERROR, &format!("load kernels PTX: {e:?}")))?;
    let flash_fn = module
        .load_function("flash_attn_fwd")
        .map_err(|e| err(RUNTIME_ERROR, &format!("flash_attn_fwd: {e:?}")))?;
    // The kernel double-buffers K/V in 68 KiB of shared memory, above the
    // 48 KiB static limit. The `CudaFunction` wrapper for this is `pub(crate)`
    // in the pinned cuda-core rev, so drive the driver attribute directly.
    unsafe {
        sys::cuFuncSetAttribute(
            flash_fn.cu_function(),
            sys::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            FLASH_SMEM_BYTES as i32,
        )
        .result()
    }
    .map_err(|e| err(RUNTIME_ERROR, &format!("flash dynamic smem opt-in: {e:?}")))?;
    let rt: &'static Runtime = Box::leak(Box::new(Runtime {
        ctx,
        _module: module,
        flash_fn,
    }));
    map.insert(device, rt);
    Ok(rt)
}

/// Validate a CUDA float tensor of the given bit width, `ndim`, and contiguity.
fn check(name: &str, t: &Tensor, bits: u8, ndim: usize) -> Result<()> {
    if t.device().device_type != DLDeviceType::kDLCUDA {
        return Err(err(TYPE_ERROR, &format!("{name} must be a CUDA tensor")));
    }
    let dt = t.dtype();
    if dt.code != DLDataTypeCode::kDLFloat as u8 || dt.bits != bits || dt.lanes != 1 {
        return Err(err(TYPE_ERROR, &format!("{name} must be float{bits}")));
    }
    if t.ndim() != ndim {
        return Err(err(VALUE_ERROR, &format!("{name} must be {ndim}-D")));
    }
    if !t.is_contiguous() {
        return Err(err(VALUE_ERROR, &format!("{name} must be contiguous")));
    }
    // 16-byte `cp.async` staging requires a 16-byte-aligned base pointer.
    if bits == 16 && (t.data_ptr() as u64) % 16 != 0 {
        return Err(err(VALUE_ERROR, &format!("{name} data pointer must be 16-byte aligned")));
    }
    Ok(())
}

/// Low-level flash-attention forward. See the module docs for the contract.
fn flash_attn_fwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    lse: Tensor,
    alibi: Tensor,
    params: Tensor,
) -> Result<()> {
    check("q", &q, 16, 3)?;
    check("k", &k, 16, 3)?;
    check("v", &v, 16, 3)?;
    check("o", &o, 16, 3)?;
    check("lse", &lse, 32, 2)?;

    let bh = q.shape()[0];
    let seqlen_q = q.shape()[1];
    let seqlen_k = k.shape()[1];
    if q.shape()[2] != HEAD_DIM {
        return Err(err(VALUE_ERROR, &format!("head dim must be {HEAD_DIM}, got {}", q.shape()[2])));
    }
    if k.shape() != [bh, seqlen_k, HEAD_DIM] || v.shape() != [bh, seqlen_k, HEAD_DIM] {
        return Err(err(VALUE_ERROR, "k, v must be [bh, seqlen_k, 128] matching q's bh"));
    }
    if o.shape() != [bh, seqlen_q, HEAD_DIM] {
        return Err(err(VALUE_ERROR, "o must be [bh, seqlen_q, 128]"));
    }
    if lse.shape() != [bh, seqlen_q] {
        return Err(err(VALUE_ERROR, "lse must be [bh, seqlen_q]"));
    }
    if bh <= 0 || bh > MAX_BH {
        return Err(err(VALUE_ERROR, &format!("bh must be in 1..={MAX_BH}, got {bh}")));
    }
    if seqlen_q <= 0 || seqlen_q % BLOCK != 0 || seqlen_k <= 0 || seqlen_k % BLOCK != 0 {
        return Err(err(VALUE_ERROR, &format!("seqlen_q/seqlen_k must be positive multiples of {BLOCK}, got {seqlen_q}/{seqlen_k}")));
    }

    // Scalar config from the CPU params vector.
    if params.device().device_type != DLDeviceType::kDLCPU {
        return Err(err(TYPE_ERROR, "params must be a CPU tensor"));
    }
    let p = params.data_as_slice::<f64>()?;
    if p.len() != 6 {
        return Err(err(VALUE_ERROR, "params must have 6 elements"));
    }
    let scale = p[0] as f32;
    let tanh_scale = p[1] as f32;
    let window_left = p[2] as i32;
    let window_right = p[3] as i32;
    let has_alibi = p[4] as u32;
    let alibi_causal = p[5] as u32;

    check("alibi", &alibi, 32, 1)?;
    if has_alibi != 0 && alibi.shape()[0] < bh {
        return Err(err(VALUE_ERROR, "alibi must have at least bh slopes"));
    }

    let device = q.device().device_id;
    for (name, t) in [("k", &k), ("v", &v), ("o", &o), ("lse", &lse), ("alibi", &alibi)] {
        if t.device().device_id != device {
            return Err(err(VALUE_ERROR, &format!("{name} must be on the same device as q")));
        }
    }
    let o_ptr = o.data_ptr() as u64;
    for (name, t) in [("q", &q), ("k", &k), ("v", &v)] {
        if t.data_ptr() as u64 == o_ptr {
            return Err(err(VALUE_ERROR, &format!("o must not alias {name}")));
        }
    }

    let rt = runtime(device)?;
    let stream = unsafe { TVMFFIEnvGetStream(DLDeviceType::kDLCUDA as i32, device) };

    // Kernel ABI: each slice is (ptr, len); then the scalar config. Lengths are
    // element counts (u32-pair count for the f16 tensors, f32 count for lse/alibi).
    let hd_u32 = (HEAD_DIM / 2) as u64;
    let mut q_ptr = q.data_ptr() as u64;
    let mut q_len = bh as u64 * seqlen_q as u64 * hd_u32;
    let mut k_ptr = k.data_ptr() as u64;
    let mut k_len = bh as u64 * seqlen_k as u64 * hd_u32;
    let mut v_ptr = v.data_ptr() as u64;
    let mut v_len = k_len;
    let mut o_ptr = o_ptr;
    let mut o_len = q_len;
    let mut lse_ptr = lse.data_ptr() as u64;
    let mut lse_len = bh as u64 * seqlen_q as u64;
    let mut alibi_ptr = alibi.data_ptr() as u64;
    let mut alibi_len = alibi.shape()[0] as u64;
    let mut scale = scale;
    let mut tanh_scale = tanh_scale;
    let mut window_left = window_left;
    let mut window_right = window_right;
    let mut seqlen_q_u = seqlen_q as u32;
    let mut seqlen_k_u = seqlen_k as u32;
    let mut has_alibi = has_alibi;
    let mut alibi_causal = alibi_causal;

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
        (&mut scale as *mut f32).cast(),
        (&mut tanh_scale as *mut f32).cast(),
        (&mut window_left as *mut i32).cast(),
        (&mut window_right as *mut i32).cast(),
        (&mut seqlen_q_u as *mut u32).cast(),
        (&mut seqlen_k_u as *mut u32).cast(),
        (&mut has_alibi as *mut u32).cast(),
        (&mut alibi_causal as *mut u32).cast(),
    ];

    rt.ctx
        .bind_to_thread()
        .map_err(|e| err(RUNTIME_ERROR, &format!("bind context: {e:?}")))?;
    unsafe {
        launch_kernel(
            rt.flash_fn.cu_function(),
            ((seqlen_q / BLOCK) as u32, bh as u32, 1),
            (128, 1, 1),
            FLASH_SMEM_BYTES,
            stream.cast(),
            &mut kparams,
        )
    }
    .map_err(|e| err(RUNTIME_ERROR, &format!("launch flash_attn_fwd: {e:?}")))
}

/// TVM FFI ABI entry point (`tvm_ffi.load_module(...).flash_attn_fwd`).
///
/// Hand-written rather than `tvm_ffi_dll_export_typed_func!` because the symbol
/// must be unmangled for `dlsym` and the macro does not add `#[no_mangle]`.
///
/// # Safety
/// Called by the tvm-ffi runtime with `num_args` valid `TVMFFIAny` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __tvm_ffi_flash_attn_fwd(
    _handle: *mut c_void,
    args: *const tvm_ffi_sys::TVMFFIAny,
    num_args: i32,
    result: *mut tvm_ffi_sys::TVMFFIAny,
) -> i32 {
    let packed = unsafe {
        std::slice::from_raw_parts(args as *const tvm_ffi::any::AnyView, num_args as usize)
    };
    match tvm_ffi::function_internal::call_packed_callable(flash_attn_fwd, packed) {
        Ok(value) => {
            unsafe { *result = tvm_ffi::any::Any::into_raw_ffi_any(value) };
            0
        }
        Err(error) => {
            Error::set_raised(&error);
            -1
        }
    }
}
