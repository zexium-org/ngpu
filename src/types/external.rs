use super::TextureFormat;

/// Nonzero native handle owned by another API; interpretation is per
/// [`ExternalHandle`] variant. ngpu never refcounts it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NativeHandle(std::num::NonZeroUsize);

impl NativeHandle {
    /// From a nonzero raw value; 0 is `None`.
    #[must_use]
    pub const fn new(raw: usize) -> Option<Self> {
        match std::num::NonZeroUsize::new(raw) {
            Some(raw) => Some(Self(raw)),
            None => None,
        }
    }

    #[must_use]
    /// The raw nonzero handle value, for the owning API's calls.
    pub const fn get(self) -> usize {
        self.0.get()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// One dma-buf memory plane: which fd, and where the plane sits in it.
pub struct DmaBufPlane {
    /// Index into `ExternalHandle::DmaBuf::fds`. Unless every plane
    /// shares one index, binding is disjoint: each plane gets its own
    /// memory, even planes sharing an index with each other.
    pub fd_index: usize,
    /// Byte offset of the plane within its fd's allocation.
    pub offset: u64,
    /// Bytes between consecutive rows in the fd allocation.
    pub row_pitch: u64,
}

/// External resource kind. ngpu duplicates only what import needs
/// (dma-buf `dup`); caller keeps ownership of fd/handle.
#[derive(Debug)]
pub enum ExternalHandle {
    /// Linux dma-buf. One shared `fd_index` across all planes binds a
    /// single memory; any differing index makes binding disjoint, with
    /// one memory per plane.
    #[cfg(unix)]
    DmaBuf {
        /// Fds backing the whole image.
        fds: Vec<std::os::fd::OwnedFd>,
        /// DRM format modifier describing the tiling/compression layout.
        modifier: u64,
        /// Memory-plane layout in format plane order, plus any aux
        /// planes the DRM modifier requires after them.
        planes: Vec<DmaBufPlane>,
    },
    /// Windows shared handle (`OpenSharedHandle`).
    Win32Shared(NativeHandle),
    /// macOS `IOSurfaceRef`.
    IoSurface(NativeHandle),
}

/// External synchronization object kind.
#[derive(Debug)]
pub enum ExternalFenceHandle {
    /// Vulkan timeline semaphore opaque fd.
    #[cfg(unix)]
    OpaqueFd(std::os::fd::OwnedFd),
    /// `ID3D12Fence` shared handle.
    Win32Shared(NativeHandle),
    /// `MTLSharedEvent` pointer.
    MetalSharedEvent(NativeHandle),
}

/// Producer completion point.
///
/// The host waits for `value` at import before first GPU use. The
/// wait is unbounded: if the producer never signals `value`, import
/// blocks. Pass `None` for [`ExternalTextureDesc::acquire`] when
/// already synchronized.
#[derive(Debug)]
pub struct ExternalFence {
    /// Synchronization object the producer signals.
    pub handle: ExternalFenceHandle,
    /// Timeline value to wait for.
    pub value: u64,
}

/// One external-image plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExternalPlane {
    /// Plane width in pixels.
    pub width: std::num::NonZeroU32,
    /// Plane height in pixels.
    pub height: std::num::NonZeroU32,
    /// Plane read format.
    pub format: TextureFormat,
}

/// External import descriptor with a compile-time plane count;
/// `planes[0]` sets image dimensions.
#[derive(Debug)]
pub struct ExternalTextureDesc<'a, const PLANES: usize> {
    /// Optional debug label; applied to the imported image where the backend supports naming (Vulkan).
    pub label: Option<&'a str>,
    /// Planes (1 to 3 for a video frame, 1 for a single texture).
    pub planes: &'a [ExternalPlane; PLANES],
    /// Native handle of the external image; ownership stays with the caller.
    pub handle: &'a ExternalHandle,
    /// Producer completion; `None` means already synchronized. When
    /// set, import waits unboundedly for the producer to signal it.
    pub acquire: Option<&'a ExternalFence>,
}

impl<const PLANES: usize> ExternalTextureDesc<'_, PLANES> {
    /// Erase the plane count for the backend import path.
    #[must_use]
    pub(crate) const fn as_import(&self) -> crate::external_import::ExternalImportDesc<'_> {
        crate::external_import::ExternalImportDesc {
            #[cfg(all(feature = "vulkan", unix))]
            label: self.label,
            planes: self.planes,
            handle: self.handle,
            acquire: self.acquire,
        }
    }
}
