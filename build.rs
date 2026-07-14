use std::process::Command;

fn main() {
    // libtvm_ffi.so ships inside the Python `apache-tvm-ffi` package (the
    // tvm-ffi / tvm-ffi-sys crates link against it via `tvm-ffi-config`).
    // Bake its location into the cdylib's rpath so `dlopen` finds it even in
    // processes that have not imported the tvm_ffi Python module first.
    let out = Command::new("tvm-ffi-config")
        .arg("--libdir")
        .output()
        .expect("tvm-ffi-config not found: `pip install apache-tvm-ffi` and put it on PATH");
    let libdir = String::from_utf8(out.stdout)
        .expect("tvm-ffi-config emitted non-UTF-8 output")
        .trim()
        .to_string();
    println!("cargo:rustc-link-arg=-Wl,-rpath,{libdir}");
}
