//! Acceleration-structure build recording.
//!
//! One entry per build kind, over build-state-proven types:
//! `build_blas` consumes `Blas<'d, Unbuilt>` and returns
//! `Blas<'d, AccelRecorded>`, the only form a TLAS instance
//! accepts. There is no erased build entry; erase state only for
//! storage, and narrow back with `try_from_erased`.

use super::super::encoder::FrameCommandEncoder;
use crate::accel::{AccelInstance, AccelRecorded, Blas, Tlas, Unbuilt};
use crate::api::resource::{Buffer, BufferKindMarker};
use crate::backend::{AccelBuildCommand, AccelInstanceRecord, GpuCommand};
use std::sync::Arc;

/// Triangle geometry for [`FrameCommandEncoder::build_blas`].
/// Buffer kind proofs are generic: any kind may hold geometry.
pub struct BlasGeometry<'d, 'a, K: BufferKindMarker, L: BufferKindMarker> {
    /// Vertex positions.
    pub vertex_buffer: &'a Buffer<'d, K>,
    /// Byte offset in the vertex buffer.
    pub vertex_offset: u64,
    /// Vertex count.
    pub vertex_count: u32,
    /// Vertex stride in bytes.
    pub vertex_stride: u32,
    /// `None` for non-indexed geometry.
    pub index_buffer: Option<&'a Buffer<'d, L>>,
    /// Byte offset in the index buffer.
    pub index_offset: u64,
    /// Index count; 0 when `index_buffer` is `None`.
    pub index_count: u32,
}

impl<'d> FrameCommandEncoder<'d, '_> {
    /// Record a BLAS build, consuming the unbuilt proof. On
    /// success the returned `Blas<'d, AccelRecorded>` is the only
    /// form a TLAS instance accepts; on validation failure the
    /// unbuilt BLAS is returned and the error is kept for
    /// [`Self::finish`].
    ///
    /// # Errors
    /// Returns `dest` unchanged when recording was rejected.
    pub fn build_blas<K: BufferKindMarker, L: BufferKindMarker>(
        &mut self,
        dest: Blas<'d, Unbuilt>,
        geometry: &BlasGeometry<'d, '_, K, L>,
    ) -> Result<Blas<'d, AccelRecorded>, Blas<'d, Unbuilt>> {
        let erased = dest.as_erased();
        if !self.validate_blas_geometry(
            geometry.vertex_buffer,
            geometry.vertex_offset,
            geometry.vertex_count,
            geometry.vertex_stride,
            geometry.index_buffer,
            geometry.index_offset,
            geometry.index_count,
        ) {
            return Err(dest);
        }
        self.check_buffer(geometry.vertex_buffer);
        if let Some(index) = geometry.index_buffer {
            self.check_buffer(index);
        }
        self.hold(erased.keepalive());
        self.hold(geometry.vertex_buffer.keepalive());
        if let Some(index) = geometry.index_buffer {
            self.hold(index.keepalive());
        }
        erased.mark_gpu_built();
        self.push(GpuCommand::BuildAccelerationStructure(
            AccelBuildCommand::BlasTriangles {
                dest: erased.handle,
                vertex_buffer: geometry.vertex_buffer.raw(),
                vertex_offset: geometry.vertex_offset,
                vertex_count: geometry.vertex_count,
                vertex_stride: geometry.vertex_stride,
                index_buffer: geometry.index_buffer.map(Buffer::raw),
                index_offset: geometry.index_offset,
                index_count: geometry.index_count,
            },
        ));
        Ok(dest.into_recorded())
    }

    /// Record a TLAS build from build-proven BLAS instances; kind
    /// and built checks do not exist on this path. Empty
    /// `instances` returns `dest` unchanged.
    ///
    /// # Errors
    /// Returns `dest` unchanged when recording was rejected.
    pub fn build_tlas(
        &mut self,
        dest: Tlas<'d, Unbuilt>,
        instances: &[AccelInstance<'d, '_>],
    ) -> Result<Tlas<'d, AccelRecorded>, Tlas<'d, Unbuilt>> {
        let erased = dest.as_erased();
        if instances.is_empty() {
            self.fail_validation("TLAS build requires at least one instance");
            return Err(dest);
        }
        let records: Arc<[AccelInstanceRecord]> = instances
            .iter()
            .map(|instance| AccelInstanceRecord {
                blas: instance.blas.as_erased().handle,
                transform: instance.transform,
                mask: instance.mask,
                custom_index: instance.custom_index.get(),
            })
            .collect();
        let held: Vec<_> = instances
            .iter()
            .map(|instance| instance.blas.as_erased().clone())
            .collect();
        erased.retain_erased_blases(&held);
        erased.mark_gpu_built();
        self.hold(erased.keepalive());
        for blas in held {
            self.hold(blas.keepalive());
        }
        self.push(GpuCommand::BuildAccelerationStructure(
            AccelBuildCommand::Tlas {
                dest: erased.handle,
                instances: records,
            },
        ));
        Ok(dest.into_recorded())
    }

    #[expect(clippy::too_many_arguments)]
    fn validate_blas_geometry<K: BufferKindMarker, L: BufferKindMarker>(
        &mut self,
        vertex_buffer: &Buffer<'d, K>,
        vertex_offset: u64,
        vertex_count: u32,
        vertex_stride: u32,
        index_buffer: Option<&Buffer<'d, L>>,
        index_offset: u64,
        index_count: u32,
    ) -> bool {
        // Vertex format is R32G32B32_FLOAT and indices R32_UINT on every
        // backend: addresses and stride are 4-byte aligned, and the last
        // vertex needs only its 12 position bytes, not a full stride.
        let vertex_len = u64::from(vertex_count.saturating_sub(1))
            .checked_mul(u64::from(vertex_stride))
            .and_then(|len| len.checked_add(12));
        let valid = vertex_count > 0
            && vertex_stride >= 12
            && vertex_stride.is_multiple_of(4)
            && vertex_offset.is_multiple_of(4)
            && vertex_len.is_some_and(|len| vertex_buffer.check_range(vertex_offset, len).is_ok())
            && index_buffer.map_or_else(
                || index_count == 0 && vertex_count.is_multiple_of(3),
                |buffer| {
                    index_count > 0
                        && index_count.is_multiple_of(3)
                        && index_offset.is_multiple_of(4)
                        && buffer
                            .check_range(index_offset, u64::from(index_count) * 4)
                            .is_ok()
                },
            );
        if !valid {
            self.fail_validation("BLAS geometry is out of range, misaligned, or inconsistent");
        }
        valid
    }
}
