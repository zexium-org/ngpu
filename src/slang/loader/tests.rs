use super::cache::{cache_is_valid, extract_files};
use std::fs;
use std::path::PathBuf;

fn temp_cache(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ngpu-slang-cache-test-{name}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    dir
}

#[test]
fn truncated_cached_library_is_invalid_and_repaired() {
    let dir = temp_cache("truncated");
    let files: &[(&str, &[u8])] = &[
        ("libslang-compiler.so", b"full library bytes"),
        ("libslang.so", b"other"),
    ];
    let sentinel = "1.0\nlibslang-compiler.so\nlibslang.so";

    extract_files(&dir, files, sentinel).expect("extract");
    assert!(cache_is_valid(&dir, files, sentinel));

    // Simulate a CI cache restore truncating the primary library while
    // leaving the sentinel intact.
    fs::write(dir.join("libslang-compiler.so"), b"full").expect("truncate");
    assert!(!cache_is_valid(&dir, files, sentinel));

    extract_files(&dir, files, sentinel).expect("re-extract");
    assert!(cache_is_valid(&dir, files, sentinel));
    assert_eq!(
        fs::read(dir.join("libslang-compiler.so")).expect("read"),
        b"full library bytes"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn load_repairs_truncated_cache_with_old_sentinel() {
    use super::{SLANG_FILES, SLANG_PRIMARY, SLANG_VERSION, SlangLibrary};
    if SLANG_FILES.is_empty() {
        return;
    }
    let dir = temp_cache("load-repair");
    fs::create_dir_all(&dir).expect("create cache dir");
    // Exact CI scenario: sentinel from an older extraction (version
    // only, no file list) and a truncated primary library.
    fs::write(dir.join("version.txt"), SLANG_VERSION).expect("old sentinel");
    fs::write(dir.join(SLANG_PRIMARY), b"truncated").expect("truncate primary");

    let library = SlangLibrary::load_from_cache_dir(Some(&dir))
        .expect("load must repair the truncated cache");
    drop(library);
    assert!(cache_is_valid(&dir, SLANG_FILES, &SlangLibrary::sentinel()));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn missing_file_and_stale_sentinel_are_invalid() {
    let dir = temp_cache("missing");
    let files: &[(&str, &[u8])] = &[("libslang.so", b"bytes")];

    extract_files(&dir, files, "1.0\nlibslang.so").expect("extract");
    assert!(!cache_is_valid(&dir, files, "2.0\nlibslang.so"));

    fs::remove_file(dir.join("libslang.so")).expect("remove");
    assert!(!cache_is_valid(&dir, files, "1.0\nlibslang.so"));

    let _ = fs::remove_dir_all(&dir);
}
