//! 加速構造ビルドの記録。

use super::{CommandEncoder, Keepalive};
use crate::accel::{AccelInstance, AccelKind, AccelerationStructure};
use crate::api::Buffer;
use crate::api::resource::check_same_runtime;
use crate::backend::{AccelBuildCommand, AccelInstanceRecord, GpuCommand};
use std::sync::Arc;

/// 加速構造ビルド。
pub enum AccelBuild<'a> {
    /// 三角形ジオメトリから BLAS を構築する。
    Blas {
        /// 構築先（BLAS）。
        dest: &'a AccelerationStructure,
        /// 頂点バッファ。
        vertex_buffer: &'a Buffer,
        /// 頂点バッファ内オフセット（バイト）。
        vertex_offset: u64,
        /// 頂点数。
        vertex_count: u32,
        /// 頂点ストライド（バイト）。
        vertex_stride: u32,
        /// インデックスバッファ。`None` で非インデックス。
        index_buffer: Option<&'a Buffer>,
        /// インデックスバッファ内オフセット（バイト）。
        index_offset: u64,
        /// インデックス数。
        index_count: u32,
    },
    /// BLAS インスタンスから TLAS を構築する。
    Tlas {
        /// 構築先（TLAS）。
        dest: &'a AccelerationStructure,
        /// インスタンス（1 件以上）。
        instances: &'a [AccelInstance<'a>],
    },
}

impl CommandEncoder {
    /// 加速構造をビルドする。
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
