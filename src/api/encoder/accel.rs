//! Acceleration-structure build recording.

use super::{CommandEncoder, Keepalive};
use crate::accel::{AccelInstance, AccelKind, AccelerationStructure};
use crate::api::Buffer;
use crate::api::resource::check_same_runtime;
use crate::backend::{AccelBuildCommand, AccelInstanceRecord, GpuCommand};
use std::sync::Arc;

pub enum AccelBuild<'a> {
    /// Build a BLAS from triangle geometry.
    Blas {
        dest: &'a AccelerationStructure,
        vertex_buffer: &'a Buffer,
        /// Byte offset in the vertex buffer.
        vertex_offset: u64,
        vertex_count: u32,
        /// Vertex stride in bytes.
        vertex_stride: u32,
        /// `None` for non-indexed geometry.
        index_buffer: Option<&'a Buffer>,
        /// Byte offset in the index buffer.
        index_offset: u64,
        index_count: u32,
    },
    /// Build a TLAS from BLAS instances.
    Tlas {
        dest: &'a AccelerationStructure,
        /// Instances (at least one).
        instances: &'a [AccelInstance<'a>],
    },
}

impl CommandEncoder {
    /// Record an acceleration-structure build.
    pub fn build_acceleration_structure(&mut self, build: &AccelBuild<'_>) {
        match build {
            AccelBuild::Blas {
                dest,
                vertex_buffer,
                vertex_offset,
                vertex_count,
                vertex_stride,
                index_buffer,
                index_offset,
                index_count,
            } => {
                let outcome =
                    check_same_runtime(&self.runtime, dest.runtime(), "acceleration structure")
                        .and_then(|()| vertex_buffer.check_runtime(&self.runtime))
                        .and_then(|()| match index_buffer {
                            Some(buffer) => buffer.check_runtime(&self.runtime),
                            None => Ok(()),
                        });
                if !self.check(outcome) {
                    return;
                }
                if dest.kind != AccelKind::Blas {
                    self.fail_validation("BLAS build requires a BLAS destination");
                    return;
                }
                self.hold(Arc::new((*dest).clone()) as Keepalive);
                self.hold(vertex_buffer.keepalive());
                if let Some(index) = index_buffer {
                    self.hold(index.keepalive());
                }
                dest.mark_gpu_built();
                self.push(GpuCommand::BuildAccelerationStructure(
                    AccelBuildCommand::BlasTriangles {
                        dest: dest.handle,
                        vertex_buffer: vertex_buffer.raw(),
                        vertex_offset: *vertex_offset,
                        vertex_count: *vertex_count,
                        vertex_stride: *vertex_stride,
                        index_buffer: index_buffer.map(Buffer::raw),
                        index_offset: *index_offset,
                        index_count: *index_count,
                    },
                ));
            }
            AccelBuild::Tlas { dest, instances } => self.build_tlas(dest, instances),
        }
    }

    fn build_tlas(&mut self, dest: &AccelerationStructure, instances: &[AccelInstance<'_>]) {
        let outcome = check_same_runtime(&self.runtime, dest.runtime(), "acceleration structure")
            .and_then(|()| {
                instances.iter().try_for_each(|instance| {
                    check_same_runtime(
                        &self.runtime,
                        instance.blas.runtime(),
                        "acceleration structure",
                    )
                })
            });
        if !self.check(outcome) {
            return;
        }
        if dest.kind != AccelKind::Tlas {
            self.fail_validation("TLAS build requires a TLAS destination");
            return;
        }
        if instances.is_empty() {
            self.fail_validation("TLAS build requires at least one instance");
            return;
        }
        if instances
            .iter()
            .any(|instance| instance.blas.kind != AccelKind::Blas)
        {
            self.fail_validation("TLAS instances must reference BLAS structures");
            return;
        }
        let records: Arc<[AccelInstanceRecord]> = instances
            .iter()
            .map(|instance| AccelInstanceRecord {
                blas: instance.blas.handle,
                transform: instance.transform,
                mask: instance.mask,
                custom_index: instance.custom_index,
            })
            .collect();
        dest.retain_blases(instances);
        dest.mark_gpu_built();
        self.hold(Arc::new(dest.clone()));
        for instance in instances {
            self.hold(Arc::new(instance.blas.clone()));
        }
        self.push(GpuCommand::BuildAccelerationStructure(
            AccelBuildCommand::Tlas {
                dest: dest.handle,
                instances: records,
            },
        ));
    }
}
