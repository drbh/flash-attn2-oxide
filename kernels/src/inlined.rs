// Thin device wrappers around PTX, conversion, and MMA intrinsics used by the hot path.

use cuda_device::convert::cvt_f16x2_f32;
use cuda_device::device;
use cuda_device::ptx_asm;
use cuda_device::wmma::{mma_m16n8k16_f32_bf16, mma_m16n8k16_f32_f16};

#[device]
pub fn fast_exp2(x: f32) -> f32 {
    let y: f32;
    unsafe {
        ptx_asm!("ex2.approx.f32 %0, %1;", out("=f") y, in("f") x, options(register_only));
    }
    y
}

#[device]
pub fn fmax(a: f32, b: f32) -> f32 {
    let out: f32;
    unsafe {
        ptx_asm!("max.f32 %0, %1, %2;", out("=f") out, in("f") a, in("f") b);
    }
    out
}

#[device]
pub fn tanh_approx(x: f32) -> f32 {
    let out: f32;
    unsafe {
        ptx_asm!("tanh.approx.f32 %0, %1;", out("=f") out, in("f") x);
    }
    out
}

#[device]
pub fn lg2_approx(x: f32) -> f32 {
    let l2: f32;
    unsafe {
        ptx_asm!("lg2.approx.f32 %0, %1;", out("=f") l2, in("f") x);
    }
    l2
}

#[device]
pub fn fabs(x: f32) -> f32 {
    let out: f32;
    unsafe {
        ptx_asm!("abs.f32 %0, %1;", out("=f") out, in("f") x);
    }
    out
}

#[device]
pub fn cvt_bf16x2_f32(lo: f32, hi: f32) -> u32 {
    let out: u32;
    unsafe {
        ptx_asm!("cvt.rn.bf16x2.f32 %0, %2, %1;", out("=r") out, in("f") lo, in("f") hi);
    }
    out
}

#[device]
pub fn mma<const BF16: bool>(c: [f32; 4], a: [u32; 4], b: [u32; 2]) -> [f32; 4] {
    unsafe {
        if BF16 {
            mma_m16n8k16_f32_bf16(c, a, b)
        } else {
            mma_m16n8k16_f32_f16(c, a, b)
        }
    }
}

#[device]
pub fn cvt<const BF16: bool>(lo: f32, hi: f32) -> u32 {
    if BF16 {
        cvt_bf16x2_f32(lo, hi)
    } else {
        cvt_f16x2_f32(lo, hi)
    }
}
