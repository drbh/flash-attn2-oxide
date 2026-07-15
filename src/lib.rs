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

const HEAD_DIMS: [i64; 6] = [32, 64, 96, 128, 192, 256];

#[derive(Clone, Copy)]
struct Tile {
    rows: i64,
    threads: u32,
    keys: usize,
    k32: bool,
}

const K32_BUCKETS: [i64; 4] = [96, 128, 192, 256];

fn default_tile(bucket: i64) -> Tile {
    let rows = if bucket <= 64 { 64 } else { 128 };
    Tile {
        rows,
        threads: (rows * 2) as u32,
        keys: 64,
        k32: false,
    }
}

fn k32_tile(bucket: i64) -> Tile {
    let threads = if bucket <= 128 { 128 } else { 256 };
    Tile {
        rows: 128,
        threads,
        keys: 32,
        k32: true,
    }
}

fn flash_tile(bucket: i64, masked: bool, ctas: i64, sm_count: i64) -> Tile {
    match bucket {
        96 if !masked && ctas >= 2 * sm_count => k32_tile(bucket),
        192 | 256 => k32_tile(bucket),
        _ => default_tile(bucket),
    }
}

const MAX_BH: i64 = 65535;

const SMEM_BUDGET: usize = 101_376;

const SMEM_PAD_U32: usize = 4;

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

fn flash_kernel_name(bucket: i64, k32: bool, bf16: bool) -> String {
    format!(
        "flash_attn_fwd_d{bucket}{}{}",
        if k32 { "_k32" } else { "" },
        if bf16 { "_bf16" } else { "" }
    )
}

const KERNELS_PTX: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels-ptx/flash_attn2_kernels.ptx"
));

unsafe extern "C" {
    fn TVMFFIEnvTensorAlloc(prototype: *mut DLTensor, out: *mut TVMFFIObjectHandle) -> i32;
}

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

    fns: HashMap<(i64, bool, bool), CudaFunction>,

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

#[derive(Clone, Copy)]
struct Strides {
    batch: u32,
    seq: u32,
    head: u32,
}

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
            continue;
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
        let st_u32 = st / 2;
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
        None => (0u32, q.data_ptr() as u64, 0u64, 0u32),
    };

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

    if wl < 0 && wr >= 0 {
        wl = seqlen_k;
    }
    if wl >= 0 && wr < 0 {
        wr = seqlen_k;
    }

    let out = alloc_tensor(&[b, seqlen_q, h, d], q.dtype(), device)?;
    let lse = alloc_tensor(
        &[b, h, seqlen_q],
        DLDataType::new(DLDataTypeCode::kDLFloat, 32, 1),
        device,
    )?;

    let bucket = *HEAD_DIMS.iter().find(|&&x| x >= d).unwrap();
    let rt = runtime(device.device_id)?;

    let ctas_128 = ((seqlen_q + 127) / 128) * bh;
    let tile = flash_tile(bucket, wl >= 0 || wr >= 0, ctas_128, rt.sm_count);
    let stream = unsafe { TVMFFIEnvGetStream(DLDeviceType::kDLCUDA as i32, device.device_id) };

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

    let make_array = Function::get_global("ffi.Array")?;
    make_array.call_packed(&[AnyView::from(&out), AnyView::from(&lse)])
}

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
