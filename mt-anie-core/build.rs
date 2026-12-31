use std::path::{Path, PathBuf};

fn main() {
    // Link the system SQLite (same library Python's sqlite3 module
    // uses) so schema, FTS5 unicode61 tokenization and bm25 rank
    // match exactly. No external crates are used anywhere.
    //
    // This must be `rustc-link-lib`, not `rustc-link-arg`: link-lib
    // propagates to dependent crates, link-arg does not, so a
    // dependent binary previously failed to link.
    //
    // Plain `-lsqlite3` needs the development symlink libsqlite3.so,
    // which minimal systems (this one included) may not have: they
    // ship only the runtime libsqlite3.so.0. In that case link the
    // versioned file verbatim (`-l:libsqlite3.so.0`), which the
    // linker finds in the same directories.
    println!("cargo:rerun-if-env-changed=SQLITE3_LIB_DIR");

    if let Ok(dir) = std::env::var("SQLITE3_LIB_DIR") {
        println!("cargo:rustc-link-search=native={dir}");
        link_from(Path::new(&dir));
        return;
    }

    // Standard library directories, in linker-search-like order.
    let candidates = [
        "/usr/lib/x86_64-linux-gnu",
        "/lib/x86_64-linux-gnu",
        "/usr/lib/aarch64-linux-gnu",
        "/lib/aarch64-linux-gnu",
        "/usr/lib64",
        "/usr/lib",
        "/usr/local/lib",
        "/opt/homebrew/lib",
    ];
    for dir in candidates {
        let dir = Path::new(dir);
        if dir.join("libsqlite3.so").exists() || dir.join("libsqlite3.dylib").exists() {
            println!("cargo:rustc-link-search=native={}", dir.display());
            println!("cargo:rustc-link-lib=sqlite3");
            return;
        }
        if dir.join("libsqlite3.so.0").exists() {
            println!("cargo:rustc-link-search=native={}", dir.display());
            println!("cargo:rustc-link-lib=dylib:+verbatim=libsqlite3.so.0");
            return;
        }
    }

    // Nothing found by probing (e.g. macOS system library, or a
    // linker configured with extra search paths): let the linker
    // resolve plain -lsqlite3.
    println!("cargo:rustc-link-lib=sqlite3");
}

fn link_from(dir: &Path) {
    let versioned: PathBuf = dir.join("libsqlite3.so.0");
    let plain_so = dir.join("libsqlite3.so");
    let plain_dylib = dir.join("libsqlite3.dylib");
    if plain_so.exists() || plain_dylib.exists() || !versioned.exists() {
        println!("cargo:rustc-link-lib=sqlite3");
    } else {
        println!("cargo:rustc-link-lib=dylib:+verbatim=libsqlite3.so.0");
    }
}
