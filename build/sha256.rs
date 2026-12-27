use std::fmt::Write as _;
use std::fs;
use std::io::{self, Read};
use std::path::Path;

use crate::FileRecords;
use crate::util::invalid_data;

/// Dependency-free, avoiding a build dependency just to verify Slang archives and cached libraries.
struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffer_len: usize,
    total_len: u64,
}

impl Sha256 {
    #[rustfmt::skip]
    const K: [u32; 64] = [
        0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4,
        0xab1c_5ed5, 0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe,
        0x9bdc_06a7, 0xc19b_f174, 0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f,
        0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da, 0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
        0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967, 0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc,
        0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b,
        0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070, 0x19a4_c116,
        0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
        0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7,
        0xc671_78f2,
    ];

    const fn new() -> Self {
        Self {
            state: [
                0x6a09_e667,
                0xbb67_ae85,
                0x3c6e_f372,
                0xa54f_f53a,
                0x510e_527f,
                0x9b05_688c,
                0x1f83_d9ab,
                0x5be0_cd19,
            ],
            buffer: [0; 64],
            buffer_len: 0,
            total_len: 0,
        }
    }

    fn update(&mut self, mut input: &[u8]) {
        self.total_len = self.total_len.wrapping_add(input.len() as u64);
        if self.buffer_len > 0 {
            let take = (64 - self.buffer_len).min(input.len());
            let (head, rest) = input.split_at(take);
            for (dst, &src) in self.buffer.iter_mut().skip(self.buffer_len).zip(head) {
                *dst = src;
            }
            self.buffer_len += take;
            input = rest;
            if self.buffer_len == 64 {
                let block = self.buffer;
                self.compress(&block);
                self.buffer_len = 0;
            }
        }
        while let Some((block, rest)) = input.split_first_chunk::<64>() {
            self.compress(block);
            input = rest;
        }
        if !input.is_empty() {
            for (dst, &src) in self.buffer.iter_mut().zip(input) {
                *dst = src;
            }
            self.buffer_len = input.len();
        }
    }

    const fn round(state: &mut [u32; 8], constant: u32, word: u32) {
        let sigma1 =
            state[4].rotate_right(6) ^ state[4].rotate_right(11) ^ state[4].rotate_right(25);
        let choose = (state[4] & state[5]) ^ ((!state[4]) & state[6]);
        let temp1 = state[7]
            .wrapping_add(sigma1)
            .wrapping_add(choose)
            .wrapping_add(constant)
            .wrapping_add(word);
        let sigma0 =
            state[0].rotate_right(2) ^ state[0].rotate_right(13) ^ state[0].rotate_right(22);
        let majority = (state[0] & state[1]) ^ (state[0] & state[2]) ^ (state[1] & state[2]);
        let temp2 = sigma0.wrapping_add(majority);
        state.rotate_right(1);
        state[0] = temp1.wrapping_add(temp2);
        state[4] = state[4].wrapping_add(temp1);
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut window = [0u32; 16];
        let (chunks, _) = block.as_chunks::<4>();
        for (word, &bytes) in window.iter_mut().zip(chunks) {
            *word = u32::from_be_bytes(bytes);
        }
        let mut state = self.state;
        for (&constant, &word) in Self::K.iter().zip(&window) {
            Self::round(&mut state, constant, word);
        }
        for &constant in Self::K.iter().skip(16) {
            let small0 = window[1].rotate_right(7) ^ window[1].rotate_right(18) ^ (window[1] >> 3);
            let small1 =
                window[14].rotate_right(17) ^ window[14].rotate_right(19) ^ (window[14] >> 10);
            let word = window[0]
                .wrapping_add(small0)
                .wrapping_add(window[9])
                .wrapping_add(small1);
            window.rotate_left(1);
            window[15] = word;
            Self::round(&mut state, constant, word);
        }
        for (target, value) in self.state.iter_mut().zip(state) {
            *target = target.wrapping_add(value);
        }
    }

    fn finalize(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        while self.buffer_len != 56 {
            self.update(&[0]);
        }
        let len_bytes = bit_len.to_be_bytes();
        self.buffer[56..64].copy_from_slice(&len_bytes);
        let block = self.buffer;
        self.compress(&block);
        self.state
            .iter()
            .fold(String::with_capacity(64), |mut out, word| {
                let _ = write!(out, "{word:08x}");
                out
            })
    }
}

pub fn sha256_file(path: &Path) -> io::Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        let read = file.read(buffer.as_mut_slice())?;
        if read == 0 {
            break;
        }
        let chunk = buffer
            .get(..read)
            .ok_or_else(|| io::Error::other("read returned more bytes than the buffer holds"))?;
        hasher.update(chunk);
    }
    Ok(hasher.finalize())
}

pub fn verify_sha256(path: &Path, expected: &str, description: &str) -> io::Result<()> {
    let actual = sha256_file(path).map_err(|e| {
        io::Error::new(
            e.kind(),
            format!("cannot read {description} {}: {e}", path.display()),
        )
    })?;
    if actual != expected {
        return Err(invalid_data(format!(
            "SHA-256 mismatch for {description} {}: expected {expected}, got {actual}",
            path.display()
        )));
    }
    Ok(())
}

pub fn verify_slang_dir(dir: &Path, files: &[String], records: &FileRecords) -> io::Result<()> {
    for file in files {
        let record = records.get(file).ok_or_else(|| {
            invalid_data(format!("Slang cache metadata has no SHA-256 for {file}"))
        })?;
        verify_sha256(&dir.join(file), &record.sha256, "Slang library")?;
        verify_library_magic(&dir.join(file))?;
    }
    Ok(())
}

/// Rejects extractor-mangled libraries whose hash was recorded after mangling,
/// so hash verification alone cannot catch them: `python3 -m zipfile` turns a
/// symlink entry (e.g. `libslang-compiler.so` -> `libslang-compiler.so.0.<ver>`)
/// into a regular file holding the link target text, and that 32-byte file was
/// hashed, cached, embedded, and only failed at dlopen with "file too short".
fn verify_library_magic(path: &Path) -> io::Result<()> {
    let mut file = fs::File::open(path)?;
    let mut magic = [0u8; 4];
    let read = file.read(&mut magic)?;
    let magic = magic.get(..read).unwrap_or_default();
    let known = magic.starts_with(b"\x7fELF")
        || magic.starts_with(b"MZ")
        || matches!(
            magic,
            b"\xfe\xed\xfa\xce"
                | b"\xfe\xed\xfa\xcf"
                | b"\xce\xfa\xed\xfe"
                | b"\xcf\xfa\xed\xfe"
                | b"\xca\xfe\xba\xbe"
        );
    if known {
        Ok(())
    } else {
        Err(invalid_data(format!(
            "Slang library {} is not an ELF/Mach-O/PE binary ({} bytes, starts {magic:02x?}); \
             the archive extractor likely mangled a symlink entry",
            path.display(),
            fs::metadata(path).map_or(0, |m| m.len())
        )))
    }
}
