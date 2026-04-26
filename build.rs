fn main() {
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let lib_dir = std::path::Path::new(&manifest_dir).join("lib");
    println!("cargo:rustc-env=ORT_DYLIB_PATH={}", lib_dir.join("onnxruntime.dll").display());
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rerun-if-changed=lib/onnxruntime.dll");
}
