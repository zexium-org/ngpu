//! Catch Objective-C exceptions from Metal so libtest does not abort with
//! "Rust cannot catch foreign exceptions".
//!
//! Temporary diagnostics for the mesh-shader CI abort on macos-15.

use anyhow::Result;
use std::panic::AssertUnwindSafe;

pub(super) fn catch_objc<T>(label: &str, f: impl FnOnce() -> T) -> Result<T> {
    eprintln!("[ngpu-mesh] enter {label}");
    match objc2::exception::catch(AssertUnwindSafe(f)) {
        Ok(value) => {
            eprintln!("[ngpu-mesh] leave {label}");
            Ok(value)
        }
        Err(exception) => {
            let msg =
                exception.map_or_else(|| "<nil NSException>".to_owned(), |e| format!("{e:?}"));
            eprintln!("[ngpu-mesh] NSException in {label}: {msg}");
            anyhow::bail!("Metal NSException in {label}: {msg}");
        }
    }
}
