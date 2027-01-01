use anyhow::Result;

pub const STAGING_COPY_ALIGN: u64 = 256;
pub const DEFAULT_STAGING_CHUNK_SIZE: u64 = 256 * 1024;

pub trait BeltChunk: Sized {
    fn capacity(&self) -> u64;
    fn offset(&self) -> u64;
    fn offset_mut(&mut self) -> &mut u64;
    /// # Safety
    /// Write only within `[mapped_ptr(), mapped_ptr() + capacity())`.
    fn mapped_ptr(&self) -> *mut u8;

    #[inline]
    fn reset(&mut self) {
        *self.offset_mut() = 0;
    }
}

pub struct StagingBeltCore<C> {
    pub free: Vec<C>,
    pub active: Vec<C>,
    pub in_flight: Vec<(u64, Vec<C>)>,
    pub chunk_size: u64,
}

/// Chunks owned by one in-progress submission. Parallel submissions each
/// hold their own session, so finishing one can never tag (and later
/// reclaim) a chunk another submission is still writing or reading.
#[cfg_attr(
    all(
        not(test),
        not(any(
            all(feature = "metal", any(target_os = "macos", target_os = "ios")),
            feature = "vulkan"
        ))
    ),
    expect(dead_code)
)]
pub struct StagingBeltSession<C> {
    pub active: Vec<C>,
}

#[cfg_attr(
    all(
        not(test),
        not(any(
            all(feature = "metal", any(target_os = "macos", target_os = "ios")),
            feature = "vulkan"
        ))
    ),
    expect(dead_code)
)]
impl<C> StagingBeltSession<C> {
    pub const fn new() -> Self {
        Self { active: Vec::new() }
    }
}

impl<C> Default for StagingBeltSession<C> {
    fn default() -> Self {
        Self::new()
    }
}

impl<C: BeltChunk> StagingBeltCore<C> {
    pub const fn new(chunk_size: u64) -> Self {
        Self {
            free: Vec::new(),
            active: Vec::new(),
            in_flight: Vec::new(),
            chunk_size,
        }
    }

    /// Write `data`, returning `(active_chunk_index, start_offset)`; the index lets the caller
    /// extract the backend resource handle. Recycles a free chunk or calls `alloc` if full.
    #[cfg_attr(
        all(not(test), not(all(feature = "dx12", target_os = "windows"))),
        expect(dead_code)
    )]
    pub fn write(
        &mut self,
        data: &[u8],
        alloc: impl FnOnce(u64) -> Result<C>,
    ) -> Result<(usize, u64)> {
        let mut active = std::mem::take(&mut self.active);
        let result = self.write_into(&mut active, data, alloc);
        self.active = active;
        result
    }

    /// Like [`Self::write`], but bump-allocates inside `session` instead of
    /// the core-wide active set; see [`StagingBeltSession`].
    #[cfg_attr(
        all(
            not(test),
            not(any(
                all(feature = "metal", any(target_os = "macos", target_os = "ios")),
                feature = "vulkan"
            ))
        ),
        expect(dead_code)
    )]
    pub fn write_session(
        &mut self,
        session: &mut StagingBeltSession<C>,
        data: &[u8],
        alloc: impl FnOnce(u64) -> Result<C>,
    ) -> Result<(usize, u64)> {
        self.write_into(&mut session.active, data, alloc)
    }

    fn write_into(
        &mut self,
        active: &mut Vec<C>,
        data: &[u8],
        alloc: impl FnOnce(u64) -> Result<C>,
    ) -> Result<(usize, u64)> {
        if data.is_empty() {
            anyhow::bail!("StagingBeltCore::write: empty data");
        }
        let len = data.len() as u64;

        if let Some(ch) = active.last_mut() {
            let start = align_up(ch.offset(), STAGING_COPY_ALIGN);
            if start + len <= ch.capacity() {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr(),
                        ch.mapped_ptr().add(usize::try_from(start)?),
                        data.len(),
                    );
                }
                *ch.offset_mut() = start + len;
                return Ok((active.len() - 1, start));
            }
        }

        let alloc_size = self.chunk_size.max(align_up(len, STAGING_COPY_ALIGN));

        let mut chunk = if let Some(pos) = self.free.iter().rposition(|c| c.capacity() >= len) {
            let mut c = self.free.swap_remove(pos);
            c.reset();
            c
        } else {
            alloc(alloc_size)?
        };

        debug_assert_eq!(chunk.offset(), 0);
        let start = 0u64;
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                chunk.mapped_ptr().add(usize::try_from(start)?),
                data.len(),
            );
        }
        *chunk.offset_mut() = start + len;
        active.push(chunk);
        Ok((active.len() - 1, start))
    }

    #[cfg_attr(
        all(not(test), not(all(feature = "dx12", target_os = "windows"))),
        expect(dead_code)
    )]
    pub fn finish(&mut self, token: u64) {
        if self.active.is_empty() {
            return;
        }
        self.in_flight
            .push((token, std::mem::take(&mut self.active)));
    }

    /// Tag only `session`'s chunks with `token`; other sessions and the
    /// core-wide active set are untouched.
    #[cfg_attr(
        all(
            not(test),
            not(any(
                all(feature = "metal", any(target_os = "macos", target_os = "ios")),
                feature = "vulkan"
            ))
        ),
        expect(dead_code)
    )]
    pub fn finish_session(&mut self, session: StagingBeltSession<C>, token: u64) {
        if session.active.is_empty() {
            return;
        }
        self.in_flight.push((token, session.active));
    }

    /// Return an unsubmitted session's chunks to the free list. Only valid
    /// when no recorded GPU work reads them (submission aborted pre-commit).
    #[cfg_attr(
        all(
            not(test),
            not(any(
                all(feature = "metal", any(target_os = "macos", target_os = "ios")),
                feature = "vulkan"
            ))
        ),
        expect(dead_code)
    )]
    pub fn release_session(&mut self, session: StagingBeltSession<C>) {
        for mut chunk in session.active {
            chunk.reset();
            self.free.push(chunk);
        }
    }

    /// Safe anytime: free chunks arrive only after their fence/timeline signaled.
    pub fn trim_free(&mut self, mut destroy: impl FnMut(C)) {
        let limit = self.chunk_size;
        let mut i = 0;
        while let Some(chunk) = self.free.get(i) {
            if chunk.capacity() > limit {
                destroy(self.free.swap_remove(i));
            } else {
                i += 1;
            }
        }
    }

    pub fn destroy_all(&mut self, mut destroy: impl FnMut(C)) {
        for ch in self.free.drain(..) {
            destroy(ch);
        }
        for ch in self.active.drain(..) {
            destroy(ch);
        }
        for (_, chunks) in self.in_flight.drain(..) {
            for ch in chunks {
                destroy(ch);
            }
        }
    }
}

#[inline]
pub const fn align_up(x: u64, a: u64) -> u64 {
    x.div_ceil(a) * a
}
