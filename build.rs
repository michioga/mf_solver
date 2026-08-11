// build.rs
use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=src/cuda/matrix_free.cu");

    let mut build = cc::Build::new();
    build.cuda(true).file("src/cuda/matrix_free.cu");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

    if target_os == "windows" {
        // MSVCによる文字コード誤認（CP932/Shift-JIS）を防ぐためUTF-8を強制
        build.flag("-Xcompiler=/utf-8");

        if let Ok(cuda_path) = env::var("CUDA_PATH") {
            let lib_path = PathBuf::from(cuda_path).join("lib").join("x64");
            println!("cargo:rustc-link-search=native={}", lib_path.display());
        } else {
            // デフォルトのCUDA 13.3ライブラリパス
            println!(
                "cargo:rustc-link-search=native=C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v13.3\\lib\\x64"
            );
        }
    } else {
        // Linux環境用フォールバック
        println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    }

    build.compile("cuda_fem");

    // CUDAランタイムをリンク
    println!("cargo:rustc-link-lib=cudart");
}
