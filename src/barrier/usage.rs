bitflags::bitflags! {
    /// Barrier access: direction bits plus kind bits (`WRITE` includes read).
    /// Every use names its kind; there is no direction-only form.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct Access: u32 {
        const READ = 1 << 0;
        const WRITE = 1 << 1;
        /// Sampled texture read.
        const SAMPLED = 1 << 2;
        /// Storage (UAV/SSBO) access.
        const STORAGE = 1 << 3;
        /// Render attachment access.
        const ATTACHMENT = 1 << 4;
        /// Copy source/destination.
        const COPY = 1 << 5;
        /// Uniform (constant buffer) read.
        const UNIFORM = 1 << 6;
        /// Indirect-argument read.
        const INDIRECT = 1 << 7;
        /// Vertex-buffer read.
        const VERTEX_FETCH = 1 << 8;
        /// Index-buffer read.
        const INDEX_FETCH = 1 << 9;

        const KIND = Self::SAMPLED.bits()
            | Self::STORAGE.bits()
            | Self::ATTACHMENT.bits()
            | Self::COPY.bits()
            | Self::UNIFORM.bits()
            | Self::INDIRECT.bits()
            | Self::VERTEX_FETCH.bits()
            | Self::INDEX_FETCH.bits();
    }
}

bitflags::bitflags! {
    /// Pipeline stages. A use names exact stages; there are no stage-set aliases.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct Stage: u32 {
        const COMPUTE = 1 << 0;
        const TRANSFER = 1 << 1;
        const VERTEX = 1 << 2;
        const FRAGMENT = 1 << 3;
        const MESH = 1 << 4;
        const RAY_TRACING = 1 << 5;
        /// Indirect-argument read stage.
        const INDIRECT = 1 << 6;
        const VERTEX_INPUT = 1 << 7;
        const COLOR_OUTPUT = 1 << 8;
        const DEPTH_STENCIL = 1 << 9;
        const PRESENT = 1 << 10;
        const ACCEL_BUILD = 1 << 11;

        const SHADER = Self::COMPUTE.bits()
            | Self::VERTEX.bits()
            | Self::FRAGMENT.bits()
            | Self::MESH.bits()
            | Self::RAY_TRACING.bits();
    }
}

/// One side of a barrier: direction+kind access at exact pipeline stages.
///
/// Fields are private and construction is limited to the named constants
/// (plus crate-internal aggregation), so every value is valid by
/// construction: non-empty stage, a direction, a kind, and never
/// `SAMPLED|WRITE`. The public vocabulary is [`BufferUse`]/[`TextureUse`],
/// which additionally keep buffer-only and texture-only kinds apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Usage {
    access: Access,
    stage: Stage,
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "named constants are the internal vocabulary; some are only used by tests and other backends"
    )
)]
impl Usage {
    pub(crate) const fn new(access: Access, stage: Stage) -> Self {
        Self { access, stage }
    }

    pub(crate) const fn access(self) -> Access {
        self.access
    }

    pub(crate) const fn stage(self) -> Stage {
        self.stage
    }

    /// Same access at `stage`; declared uses take the pass stage.
    pub(crate) const fn with_stage(self, stage: Stage) -> Self {
        Self {
            access: self.access,
            stage,
        }
    }

    pub(crate) const COMPUTE_STORAGE_WRITE: Self = Self::new(
        Access::READ.union(Access::WRITE).union(Access::STORAGE),
        Stage::COMPUTE,
    );
    pub(crate) const COMPUTE_STORAGE_READ: Self =
        Self::new(Access::READ.union(Access::STORAGE), Stage::COMPUTE);
    pub(crate) const COMPUTE_SAMPLED_READ: Self =
        Self::new(Access::READ.union(Access::SAMPLED), Stage::COMPUTE);
    pub(crate) const FRAGMENT_SAMPLED_READ: Self =
        Self::new(Access::READ.union(Access::SAMPLED), Stage::FRAGMENT);
    pub(crate) const FRAGMENT_STORAGE_WRITE: Self = Self::new(
        Access::READ.union(Access::WRITE).union(Access::STORAGE),
        Stage::FRAGMENT,
    );
    pub(crate) const VERTEX_STORAGE_READ: Self =
        Self::new(Access::READ.union(Access::STORAGE), Stage::VERTEX);
    pub(crate) const INDIRECT_READ: Self =
        Self::new(Access::READ.union(Access::INDIRECT), Stage::INDIRECT);
    pub(crate) const VERTEX_FETCH: Self = Self::new(
        Access::READ.union(Access::VERTEX_FETCH),
        Stage::VERTEX_INPUT,
    );
    pub(crate) const INDEX_FETCH: Self =
        Self::new(Access::READ.union(Access::INDEX_FETCH), Stage::VERTEX_INPUT);
    pub(crate) const COPY_READ: Self = Self::new(Access::READ.union(Access::COPY), Stage::TRANSFER);
    pub(crate) const COPY_WRITE: Self = Self::new(
        Access::READ.union(Access::WRITE).union(Access::COPY),
        Stage::TRANSFER,
    );
    pub(crate) const COLOR_ATTACHMENT_WRITE: Self = Self::new(
        Access::READ.union(Access::WRITE).union(Access::ATTACHMENT),
        Stage::COLOR_OUTPUT,
    );
    /// Depth write (clear, or depth-writing draw).
    pub(crate) const DEPTH_ATTACHMENT_WRITE: Self = Self::new(
        Access::READ.union(Access::WRITE).union(Access::ATTACHMENT),
        Stage::DEPTH_STENCIL,
    );
    /// Depth read only (load + depth test).
    pub(crate) const DEPTH_ATTACHMENT_READ: Self =
        Self::new(Access::READ.union(Access::ATTACHMENT), Stage::DEPTH_STENCIL);
    pub(crate) const PRESENT_READ: Self =
        Self::new(Access::READ.union(Access::SAMPLED), Stage::PRESENT);
    /// Acceleration-structure build input read. The build reads the buffer
    /// as both storage and uniform from the backend's point of view, so
    /// both kinds are named.
    pub(crate) const ACCEL_BUILD_READ: Self = Self::new(
        Access::READ.union(Access::STORAGE).union(Access::UNIFORM),
        Stage::ACCEL_BUILD,
    );

    #[must_use]
    pub(crate) const fn writes(self) -> bool {
        self.access.contains(Access::WRITE)
    }

    /// Kind bits only.
    #[must_use]
    pub(crate) fn kind(self) -> Access {
        self.access & Access::KIND
    }

    /// Union of access/stage bits; mixed kinds keep all bits (internal
    /// aggregation; backends see all).
    #[must_use]
    pub(crate) fn union(self, other: Self) -> Self {
        Self {
            access: self.access | other.access,
            stage: self.stage | other.stage,
        }
    }
}

macro_rules! use_type {
    ($name:ident, $doc:literal, $($(#[$attr:meta])* $konst:ident = $access:expr, $stage:expr;)*) => {
        #[doc = $doc]
        ///
        /// Construction is limited to the named constants, so invalid
        /// direction/kind/stage combinations are unrepresentable. In
        /// `declare_uses` the stage is replaced by the declaring pass's
        /// stage; only the access (direction+kind) is taken from the
        /// constant. In an explicit barrier the constant is used as-is.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub struct $name(Usage);

        impl $name {
            $($(#[$attr])* pub const $konst: Self = Self(Usage::new($access, $stage));)*

            #[must_use]
            /// Whether this use writes (needs exclusive access in a barrier).
            pub const fn writes(self) -> bool {
                self.0.writes()
            }

            pub(crate) const fn usage(self) -> Usage {
                self.0
            }

            /// Declared use at the pass stage.
            pub(crate) const fn at_stage(self, stage: Stage) -> Usage {
                self.0.with_stage(stage)
            }
        }
    };
}

use_type!(
    BufferUse,
    "A buffer use: one side of a buffer barrier, or a declared buffer use.",
    /// Storage-buffer/image read in the compute stage.
    COMPUTE_STORAGE_READ = Access::READ.union(Access::STORAGE), Stage::COMPUTE;
    /// Storage read/write in the compute stage.
    COMPUTE_STORAGE_WRITE = Access::READ.union(Access::WRITE).union(Access::STORAGE), Stage::COMPUTE;
    /// Uniform (broadcast) read in the compute stage.
    COMPUTE_UNIFORM_READ = Access::READ.union(Access::UNIFORM), Stage::COMPUTE;
    /// Storage or uniform read in compute; both kinds are synchronized.
    COMPUTE_SHADER_READ = Access::READ.union(Access::STORAGE).union(Access::UNIFORM), Stage::COMPUTE;
    /// Storage read in the vertex stage.
    VERTEX_STORAGE_READ = Access::READ.union(Access::STORAGE), Stage::VERTEX;
    /// Uniform (broadcast) read in the vertex stage.
    VERTEX_UNIFORM_READ = Access::READ.union(Access::UNIFORM), Stage::VERTEX;
    /// Storage read in the fragment stage.
    FRAGMENT_STORAGE_READ = Access::READ.union(Access::STORAGE), Stage::FRAGMENT;
    /// Storage read/write in the fragment stage.
    FRAGMENT_STORAGE_WRITE = Access::READ.union(Access::WRITE).union(Access::STORAGE), Stage::FRAGMENT;
    /// Uniform (broadcast) read in the fragment stage.
    FRAGMENT_UNIFORM_READ = Access::READ.union(Access::UNIFORM), Stage::FRAGMENT;
    /// Storage read in the mesh stage.
    MESH_STORAGE_READ = Access::READ.union(Access::STORAGE), Stage::MESH;
    /// Storage read/write in the mesh stage.
    MESH_STORAGE_WRITE = Access::READ.union(Access::WRITE).union(Access::STORAGE), Stage::MESH;
    /// Uniform (broadcast) read in the mesh stage.
    MESH_UNIFORM_READ = Access::READ.union(Access::UNIFORM), Stage::MESH;
    /// Storage read in ray-tracing shaders.
    RAY_TRACING_STORAGE_READ = Access::READ.union(Access::STORAGE), Stage::RAY_TRACING;
    /// Storage read/write in ray-tracing shaders.
    RAY_TRACING_STORAGE_WRITE = Access::READ.union(Access::WRITE).union(Access::STORAGE), Stage::RAY_TRACING;
    /// Uniform (broadcast) read in ray-tracing shaders.
    RAY_TRACING_UNIFORM_READ = Access::READ.union(Access::UNIFORM), Stage::RAY_TRACING;
    /// Indirect-argument read by the command processor.
    INDIRECT_READ = Access::READ.union(Access::INDIRECT), Stage::INDIRECT;
    /// Vertex attribute fetch by the input assembler.
    VERTEX_FETCH = Access::READ.union(Access::VERTEX_FETCH), Stage::VERTEX_INPUT;
    /// Index fetch by the input assembler.
    INDEX_FETCH = Access::READ.union(Access::INDEX_FETCH), Stage::VERTEX_INPUT;
    /// Copy source read in the transfer stage.
    COPY_READ = Access::READ.union(Access::COPY), Stage::TRANSFER;
    /// Copy destination write in the transfer stage.
    COPY_WRITE = Access::READ.union(Access::WRITE).union(Access::COPY), Stage::TRANSFER;
    /// Acceleration-structure build input read.
    ACCEL_BUILD_READ = Access::READ.union(Access::STORAGE).union(Access::UNIFORM), Stage::ACCEL_BUILD;
);

use_type!(
    TextureUse,
    "A texture use: one side of a texture barrier, or a declared texture use.",
    /// Sampled-texture read in the compute stage.
    COMPUTE_SAMPLED_READ = Access::READ.union(Access::SAMPLED), Stage::COMPUTE;
    /// Storage-buffer/image read in the compute stage.
    COMPUTE_STORAGE_READ = Access::READ.union(Access::STORAGE), Stage::COMPUTE;
    /// Storage read/write in the compute stage.
    COMPUTE_STORAGE_WRITE = Access::READ.union(Access::WRITE).union(Access::STORAGE), Stage::COMPUTE;
    /// Sampled or storage read in compute; both kinds are synchronized.
    COMPUTE_SHADER_READ = Access::READ.union(Access::SAMPLED).union(Access::STORAGE), Stage::COMPUTE;
    /// Sampled-texture read in the vertex stage.
    VERTEX_SAMPLED_READ = Access::READ.union(Access::SAMPLED), Stage::VERTEX;
    /// Storage read in the vertex stage.
    VERTEX_STORAGE_READ = Access::READ.union(Access::STORAGE), Stage::VERTEX;
    /// Sampled-texture read in the fragment stage.
    FRAGMENT_SAMPLED_READ = Access::READ.union(Access::SAMPLED), Stage::FRAGMENT;
    /// Storage read in the fragment stage.
    FRAGMENT_STORAGE_READ = Access::READ.union(Access::STORAGE), Stage::FRAGMENT;
    /// Storage read/write in the fragment stage.
    FRAGMENT_STORAGE_WRITE = Access::READ.union(Access::WRITE).union(Access::STORAGE), Stage::FRAGMENT;
    /// Sampled-texture read in the mesh stage.
    MESH_SAMPLED_READ = Access::READ.union(Access::SAMPLED), Stage::MESH;
    /// Storage read in the mesh stage.
    MESH_STORAGE_READ = Access::READ.union(Access::STORAGE), Stage::MESH;
    /// Storage read/write in the mesh stage.
    MESH_STORAGE_WRITE = Access::READ.union(Access::WRITE).union(Access::STORAGE), Stage::MESH;
    /// Sampled-texture read in ray-tracing shaders.
    RAY_TRACING_SAMPLED_READ = Access::READ.union(Access::SAMPLED), Stage::RAY_TRACING;
    /// Storage read in ray-tracing shaders.
    RAY_TRACING_STORAGE_READ = Access::READ.union(Access::STORAGE), Stage::RAY_TRACING;
    /// Storage read/write in ray-tracing shaders.
    RAY_TRACING_STORAGE_WRITE = Access::READ.union(Access::WRITE).union(Access::STORAGE), Stage::RAY_TRACING;
    /// Copy source read in the transfer stage.
    COPY_READ = Access::READ.union(Access::COPY), Stage::TRANSFER;
    /// Copy destination write in the transfer stage.
    COPY_WRITE = Access::READ.union(Access::WRITE).union(Access::COPY), Stage::TRANSFER;
    /// Color attachment read (load/blend) in the color-output stage.
    COLOR_ATTACHMENT_READ = Access::READ.union(Access::ATTACHMENT), Stage::COLOR_OUTPUT;
    /// Color attachment write in the color-output stage.
    COLOR_ATTACHMENT_WRITE = Access::READ.union(Access::WRITE).union(Access::ATTACHMENT), Stage::COLOR_OUTPUT;
    /// Depth/stencil attachment read in the depth-stencil stage.
    DEPTH_ATTACHMENT_READ = Access::READ.union(Access::ATTACHMENT), Stage::DEPTH_STENCIL;
    /// Depth/stencil attachment write in the depth-stencil stage.
    DEPTH_ATTACHMENT_WRITE = Access::READ.union(Access::WRITE).union(Access::ATTACHMENT), Stage::DEPTH_STENCIL;
    /// Swapchain image read by presentation.
    PRESENT_READ = Access::READ.union(Access::SAMPLED), Stage::PRESENT;
);
