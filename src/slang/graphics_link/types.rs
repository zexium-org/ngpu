use crate::checked::sat_u32;
use crate::types::{ResourceAccess, ResourceCategory};
use std::collections::HashMap;

/// Interpolation mode on a stage I/O field.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub enum InterpolationMode {
    /// Default perspective-correct interpolation (float types).
    Perspective,
    /// `linear` / centroid-style; treated as compatible with [`Self::Perspective`].
    Linear,
    /// `noperspective`.
    NoPerspective,
    /// `nointerpolation`.
    NoInterpolation,
}

impl InterpolationMode {
    pub(super) const fn is_compatible_with(self, other: Self) -> bool {
        match (self, other) {
            (Self::NoInterpolation, Self::NoInterpolation)
            | (Self::NoPerspective, Self::NoPerspective) => true,
            (Self::NoInterpolation | Self::NoPerspective, _)
            | (_, Self::NoInterpolation | Self::NoPerspective) => false,
            _ => true,
        }
    }

    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Perspective => "perspective",
            Self::Linear => "linear",
            Self::NoPerspective => "noperspective",
            Self::NoInterpolation => "nointerpolation",
        }
    }
}

/// One field of a stage input or output payload.
///
/// Structural identity is `(semantic, semantic_index, scalar_type, vector_size, interpolation)`.
/// `field_name` and `struct_name` are diagnostic labels only.
#[derive(Debug, Clone, PartialEq, Eq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct StageIoField {
    /// Field name.
    pub field_name: String,
    /// Declaring struct name.
    pub struct_name: String,
    /// I/O semantic name.
    pub semantic: String,
    /// Semantic index.
    pub semantic_index: u32,
    /// Scalar element type name.
    pub scalar_type: String,
    /// Vector component count.
    pub vector_size: u32,
    /// Interpolation mode.
    pub interpolation: InterpolationMode,
}

impl StageIoField {
    pub(super) fn match_key(&self) -> (String, u32) {
        (self.semantic.to_ascii_uppercase(), self.semantic_index)
    }

    pub(super) fn shape_compatible(&self, other: &Self) -> bool {
        self.scalar_type.eq_ignore_ascii_case(&other.scalar_type)
            && self.vector_size == other.vector_size
    }

    pub(super) fn describe(&self) -> String {
        let ty = if self.vector_size <= 1 {
            self.scalar_type.clone()
        } else {
            format!("{}{}", self.scalar_type, self.vector_size)
        };
        format!(
            "{}.{} : {}{} ({ty}, {})",
            self.struct_name,
            self.field_name,
            self.semantic,
            if self.semantic_index == 0
                && !self
                    .semantic
                    .chars()
                    .last()
                    .is_some_and(|c| c.is_ascii_digit())
            {
                String::new()
            } else {
                self.semantic_index.to_string()
            },
            self.interpolation.name()
        )
    }
}

/// Reflected I/O for one compiled (or source-parsed) graphics stage.
#[derive(
    Debug, Clone, Default, PartialEq, Eq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub struct StageInterface {
    /// Stage name.
    pub stage: String,
    /// Entry point name.
    pub entry_name: String,
    /// Vertex-stage inputs.
    pub vertex_inputs: Vec<StageIoField>,
    /// Mesh payload inputs.
    pub payload_inputs: Vec<StageIoField>,
    /// Mesh payload outputs.
    pub payload_outputs: Vec<StageIoField>,
    /// Fragment-stage outputs.
    pub fragment_outputs: Vec<StageIoField>,
}

/// One named bindless parameter in the merged pipeline contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineResource {
    /// Resource name.
    pub name: String,
    /// Declared type name.
    pub ty: String,
    /// Bindless category.
    pub category: ResourceCategory,
    /// Declared access.
    pub access: ResourceAccess,
    /// Element type name, for structured resources.
    pub element_type: Option<String>,
    /// Stages declaring this resource.
    pub declaring_stages: Vec<String>,
}

impl PipelineResource {
    #[must_use]
    /// Access of the bindless slot, if this resource occupies one.
    pub const fn slot_access(&self) -> Option<ResourceAccess> {
        match self.category {
            ResourceCategory::Scattered | ResourceCategory::StorageImage => Some(self.access),
            ResourceCategory::Broadcast
            | ResourceCategory::Texture
            | ResourceCategory::Sampler
            | ResourceCategory::Accel => Some(ResourceAccess::Read),
        }
    }

    #[cfg(all(feature = "dx12", target_os = "windows"))]
    pub(crate) fn slot_kind(&self) -> Option<crate::types::BindlessSlotKind> {
        use crate::types::BindlessSlotKind;
        if self.ty.starts_with("BufRO<")
            || (self.category == ResourceCategory::Scattered && self.access == ResourceAccess::Read)
        {
            Some(BindlessSlotKind::ReadOnlySrv)
        } else if matches!(
            self.category,
            ResourceCategory::Scattered | ResourceCategory::StorageImage
        ) {
            Some(BindlessSlotKind::StorageUav)
        } else if self.category == ResourceCategory::Accel {
            Some(BindlessSlotKind::ReadOnlySrv)
        } else if self.category == ResourceCategory::Broadcast {
            Some(BindlessSlotKind::UniformCbv)
        } else {
            None
        }
    }
}

/// Merged per-pipeline bindless layout.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PipelineResourceContract {
    /// Declared resources in slot order.
    pub resources: Vec<PipelineResource>,
}

impl PipelineResourceContract {
    /// Slot access per resource, in slot order.
    pub fn slot_access(&self) -> Vec<Option<ResourceAccess>> {
        self.resources
            .iter()
            .map(PipelineResource::slot_access)
            .collect()
    }

    #[must_use]
    /// Category per resource, in slot order.
    pub fn categories(&self) -> Vec<Option<ResourceCategory>> {
        self.resources.iter().map(|r| Some(r.category)).collect()
    }

    /// Expected kind and descriptor access per slot, for
    /// `set_bindings` validation.
    #[must_use]
    pub fn expected(&self) -> Vec<Option<(ResourceCategory, ResourceAccess)>> {
        self.resources
            .iter()
            .map(|r| r.slot_access().map(|access| (r.category, access)))
            .collect()
    }

    #[must_use]
    /// Slot index of the named resource, if declared.
    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.resources.iter().position(|r| r.name == name)
    }

    #[must_use]
    /// Whether no resources are declared.
    pub const fn is_empty(&self) -> bool {
        self.resources.is_empty()
    }
}

/// Read-only pipeline interface for diagnostics and named binding.
#[derive(Debug, Clone, Default)]
pub struct GraphicsPipelineInterface {
    /// Vertex inputs of the linked pipeline.
    pub vertex_input: Vec<StageIoField>,
    /// Payload links as (producer, consumer) field pairs.
    pub payload_links: Vec<(StageIoField, StageIoField)>,
    /// Fragment outputs of the linked pipeline.
    pub fragment_outputs: Vec<StageIoField>,
    /// Resource contract of the linked pipeline.
    pub resources: PipelineResourceContract,
}

/// Per-stage local-name → pipeline-slot map.
pub type SlotRemap = HashMap<String, u32>;

/// Result of linking a raster pipeline.
#[derive(Debug, Clone)]
pub struct LinkedRasterPipeline {
    pub interface: GraphicsPipelineInterface,
    pub vs_remap: SlotRemap,
    pub fs_remap: SlotRemap,
}

/// Result of linking a mesh pipeline.
#[derive(Debug, Clone)]
pub struct LinkedMeshPipeline {
    pub interface: GraphicsPipelineInterface,
    pub mesh_remap: SlotRemap,
    pub fs_remap: SlotRemap,
    pub amp_remap: SlotRemap,
}

/// Stable fingerprint of a slot remap for in-memory bytecode caches.
#[must_use]
pub fn slot_remap_fingerprint(remap: &SlotRemap) -> u64 {
    if remap.is_empty() {
        return 0;
    }
    let mut pairs: Vec<(&str, u32)> = remap.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    pairs.sort_by(|a, b| a.0.cmp(b.0));
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for (name, slot) in pairs {
        for b in name.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h ^= u64::from(slot);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// True when `remap` assigns each locally declared name to its sequential slot.
#[must_use]
pub fn remap_is_identity(local_names: &[String], remap: &SlotRemap) -> bool {
    if remap.is_empty() {
        return true;
    }
    local_names
        .iter()
        .enumerate()
        .all(|(i, name)| remap.get(name).copied() == Some(sat_u32(i)))
        && remap.len() == local_names.len()
}
