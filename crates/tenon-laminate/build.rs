fn main() {
    let sources = [
        "generated/coarseScreen/kernel.c",
        "generated/fineScore/kernel.c",
        "generated/assemblyEnergy/kernel.c",
        "generated/assemblyEnergy_vjp/kernel.c",
    ];
    for src in &sources {
        println!("cargo:rerun-if-changed={src}");
    }
    println!("cargo:rerun-if-changed=laminate/tenon.lam");
    println!("cargo:rerun-if-changed=laminate/tenon.lay");

    let mut build = cc::Build::new();
    build
        .std("c11")
        .opt_level(3)
        .warnings(false)
        .flag_if_supported("-ffp-contract=off");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "macos" && target_os != "windows" {
        build.define("LAM_USE_PTHREADS", None);
        build.flag_if_supported("-pthread");
    }

    for src in &sources {
        build.file(src);
    }

    build.compile("tenon_laminate_kernels");

    if target_os != "macos" && target_os != "windows" {
        println!("cargo:rustc-link-lib=m");
        println!("cargo:rustc-link-lib=pthread");
    }
}
