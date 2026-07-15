use std::process::Command;

fn main() {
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
