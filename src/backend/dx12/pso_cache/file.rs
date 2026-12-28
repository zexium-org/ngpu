use super::super::cast::saturating_u32;
use super::stamp::PsoCacheIdentity;
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::io::Write;
use std::path::Path;

pub(in crate::backend::dx12) const FILE_MAGIC: &[u8; 8] = b"GD12PSOB";
/// V2 adds driver version and vendor/device id; V1 files still load.
pub(in crate::backend::dx12) const FILE_VERSION: u32 = 2;
pub(in crate::backend::dx12) const FILE_VERSION_LEGACY: u32 = 1;

pub(in crate::backend::dx12) type PsoBlobMaps = (HashMap<u64, Vec<u8>>, HashMap<u64, Vec<u8>>);

pub(in crate::backend::dx12) fn load_maps(path: &Path, identity: PsoCacheIdentity) -> PsoBlobMaps {
    let empty = (
        HashMap::<u64, Vec<u8>>::new(),
        HashMap::<u64, Vec<u8>>::new(),
    );
    let Ok(data) = std::fs::read(path) else {
        return empty;
    };
    match parse_file(&data, Some(identity)) {
        Ok(parsed) => parsed,
        Err(e) => {
            tracing::warn!(
                error = %e,
                path = %path.display(),
                "ignoring DX12 PSO disk cache"
            );
            empty
        }
    }
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(len)?;
        self.0 = tail;
        Some(head)
    }

    fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
        self.take(N)?.try_into().ok()
    }

    fn u32(&mut self) -> Option<u32> {
        self.array().map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Option<u64> {
        self.array().map(u64::from_le_bytes)
    }

    fn count(&mut self) -> Option<Result<usize>> {
        self.u64().map(|n| Ok(usize::try_from(n)?))
    }
}

fn read_section(
    reader: &mut Reader<'_>,
    count: usize,
    kind: &str,
) -> Result<HashMap<u64, Vec<u8>>> {
    let mut map = HashMap::with_capacity(count);
    for _ in 0..count {
        let entry = reader
            .u64()
            .zip(reader.u32())
            .with_context(|| format!("truncated DX12 {kind} PSO entries"))?;
        let (key, blob_len) = (entry.0, usize::try_from(entry.1)?);
        let blob = reader
            .take(blob_len)
            .with_context(|| format!("truncated DX12 {kind} PSO blob"))?;
        map.insert(key, blob.to_vec());
    }
    Ok(map)
}

pub(in crate::backend::dx12) fn parse_file(
    data: &[u8],
    expected: Option<PsoCacheIdentity>,
) -> Result<PsoBlobMaps> {
    const TRUNCATED: &str = "truncated DX12 PSO cache";
    if data.len() < 8 + 4 + 8 + 8 {
        anyhow::bail!(TRUNCATED);
    }
    let mut reader = Reader(data);
    if reader.take(FILE_MAGIC.len()).context(TRUNCATED)? != FILE_MAGIC.as_slice() {
        anyhow::bail!("bad DX12 PSO cache magic");
    }

    let version = reader.u32().context(TRUNCATED)?;
    if version == FILE_VERSION {
        let identity = (reader.u64(), reader.u32(), reader.u32());
        let (Some(driver_version), Some(vendor_id), Some(device_id)) = identity else {
            anyhow::bail!("truncated DX12 PSO cache identity");
        };
        if let Some(expected) = expected {
            let got = PsoCacheIdentity {
                driver_version,
                vendor_id,
                device_id,
            };
            if got != expected {
                anyhow::bail!(
                    "DX12 PSO cache driver {driver_version:#x} vendor {vendor_id:#x} device {device_id:#x} does not match this adapter (driver {:#x} vendor {:#x} device {:#x})",
                    expected.driver_version,
                    expected.vendor_id,
                    expected.device_id,
                );
            }
        }
    } else if version != FILE_VERSION_LEGACY {
        anyhow::bail!("unsupported DX12 PSO cache version {version}");
    }

    let n_graphics = reader.count().context(TRUNCATED)??;
    let graphics = read_section(&mut reader, n_graphics, "graphics")?;

    let n_compute = reader.count().context("missing compute section")??;
    let compute = read_section(&mut reader, n_compute, "compute")?;

    Ok((graphics, compute))
}

pub(in crate::backend::dx12) fn save_maps(
    path: &Path,
    identity: PsoCacheIdentity,
    graphics: &HashMap<u64, Vec<u8>>,
    compute: &HashMap<u64, Vec<u8>>,
) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut out = Vec::new();
    out.write_all(FILE_MAGIC)?;
    out.write_all(&FILE_VERSION.to_le_bytes())?;
    out.write_all(&identity.driver_version.to_le_bytes())?;
    out.write_all(&identity.vendor_id.to_le_bytes())?;
    out.write_all(&identity.device_id.to_le_bytes())?;

    write_section(&mut out, graphics)?;
    write_section(&mut out, compute)?;

    std::fs::write(path, out)
}

fn write_section(out: &mut Vec<u8>, map: &HashMap<u64, Vec<u8>>) -> std::io::Result<()> {
    let count = u64::try_from(map.len()).unwrap_or(u64::MAX);
    out.write_all(&count.to_le_bytes())?;
    for (&key, blob) in map {
        out.write_all(&key.to_le_bytes())?;
        let len = blob
            .len()
            .min(usize::try_from(u32::MAX).unwrap_or(usize::MAX));
        out.write_all(&saturating_u32(len).to_le_bytes())?;
        out.write_all(blob.get(..len).unwrap_or(blob))?;
    }
    Ok(())
}
