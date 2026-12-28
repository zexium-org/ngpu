bitflags::bitflags! {
    /// Barrier access: direction bits plus kind bits. Legacy `Read`/`Write`
    /// are direction-only (`Write` includes read); kind is resolved later.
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

        /// Legacy: read only, kind unspecified.
        const Read = Self::READ.bits();
        /// Legacy: includes write, kind unspecified.
        const Write = Self::READ.bits() | Self::WRITE.bits();

        const DIRECTION = Self::READ.bits() | Self::WRITE.bits();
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
    /// Pipeline stages; legacy `Compute`/`Transfer`/`Render` are stage sets.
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

        /// Legacy: compute family (includes RT and indirect).
        const Compute = Self::COMPUTE.bits() | Self::RAY_TRACING.bits() | Self::INDIRECT.bits();
        /// Legacy: copy.
        const Transfer = Self::TRANSFER.bits();
        /// Legacy: all render stages.
        const Render = Self::VERTEX.bits()
            | Self::FRAGMENT.bits()
            | Self::MESH.bits()
            | Self::VERTEX_INPUT.bits()
            | Self::COLOR_OUTPUT.bits()
            | Self::DEPTH_STENCIL.bits();

        const SHADER = Self::COMPUTE.bits()
            | Self::VERTEX.bits()
            | Self::FRAGMENT.bits()
            | Self::MESH.bits()
            | Self::RAY_TRACING.bits();
    }
}

/// One side of a barrier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Usage {
    pub access: Access,
    pub stage: Stage,
}

impl Usage {
    pub const COMPUTE_STORAGE_WRITE: Self = Self {
        access: Access::READ.union(Access::WRITE).union(Access::STORAGE),
        stage: Stage::COMPUTE,
    };
    pub const COMPUTE_STORAGE_READ: Self = Self {
        access: Access::READ.union(Access::STORAGE),
        stage: Stage::COMPUTE,
    };
    pub const COMPUTE_SAMPLED_READ: Self = Self {
        access: Access::READ.union(Access::SAMPLED),
        stage: Stage::COMPUTE,
    };
    pub const FRAGMENT_SAMPLED_READ: Self = Self {
        access: Access::READ.union(Access::SAMPLED),
        stage: Stage::FRAGMENT,
    };
    pub const FRAGMENT_STORAGE_WRITE: Self = Self {
        access: Access::READ.union(Access::WRITE).union(Access::STORAGE),
        stage: Stage::FRAGMENT,
    };
    pub const VERTEX_STORAGE_READ: Self = Self {
        access: Access::READ.union(Access::STORAGE),
        stage: Stage::VERTEX,
    };
    pub const INDIRECT_READ: Self = Self {
        access: Access::READ.union(Access::INDIRECT),
        stage: Stage::INDIRECT,
    };
    pub const VERTEX_FETCH: Self = Self {
        access: Access::READ.union(Access::VERTEX_FETCH),
        stage: Stage::VERTEX_INPUT,
    };
    pub const INDEX_FETCH: Self = Self {
        access: Access::READ.union(Access::INDEX_FETCH),
        stage: Stage::VERTEX_INPUT,
    };
    pub const COPY_READ: Self = Self {
        access: Access::READ.union(Access::COPY),
        stage: Stage::TRANSFER,
    };
    pub const COPY_WRITE: Self = Self {
        access: Access::READ.union(Access::WRITE).union(Access::COPY),
        stage: Stage::TRANSFER,
    };
    pub const COLOR_ATTACHMENT_WRITE: Self = Self {
        access: Access::READ.union(Access::WRITE).union(Access::ATTACHMENT),
        stage: Stage::COLOR_OUTPUT,
    };
    /// Depth write (clear, or depth-writing draw).
    pub const DEPTH_ATTACHMENT_WRITE: Self = Self {
        access: Access::READ.union(Access::WRITE).union(Access::ATTACHMENT),
        stage: Stage::DEPTH_STENCIL,
    };
    /// Depth read only (load + depth test).
    pub const DEPTH_ATTACHMENT_READ: Self = Self {
        access: Access::READ.union(Access::ATTACHMENT),
        stage: Stage::DEPTH_STENCIL,
    };
    pub const PRESENT_READ: Self = Self {
        access: Access::READ.union(Access::SAMPLED),
        stage: Stage::PRESENT,
    };

    #[must_use]
    pub const fn writes(self) -> bool {
        self.access.contains(Access::WRITE)
    }

    /// Kind bits only.
    #[must_use]
    pub fn kind(self) -> Access {
        self.access & Access::KIND
    }

    /// Fill unspecified kind from resource type and stage.
    ///
    /// Transfer->`COPY`, indirect->`INDIRECT`, vertex-input->
    /// `VERTEX_FETCH|INDEX_FETCH`, texture attachment write->`ATTACHMENT`,
    /// render/present read->`SAMPLED`, compute read->`SAMPLED|STORAGE`,
    /// shader write->`STORAGE`, buffer read->`STORAGE|UNIFORM`. Idempotent.
    #[must_use]
    pub fn resolved(self, is_texture: bool) -> Self {
        if !self.kind().is_empty() {
            return self;
        }
        // Legacy aliases are stage sets, so union all matching rules; else-if
        // would drop kinds (e.g. Write+Compute losing STORAGE).
        let mut kind = Access::empty();
        if self.stage.contains(Stage::TRANSFER) {
            kind |= Access::COPY;
        }
        if !is_texture && self.stage.contains(Stage::INDIRECT) {
            kind |= Access::INDIRECT;
        }
        if !is_texture && self.stage.contains(Stage::VERTEX_INPUT) {
            kind |= Access::VERTEX_FETCH | Access::INDEX_FETCH;
        }
        if self.writes() {
            if is_texture
                && self
                    .stage
                    .intersects(Stage::COLOR_OUTPUT | Stage::DEPTH_STENCIL)
            {
                kind |= Access::ATTACHMENT;
            } else if self.stage.intersects(Stage::SHADER) {
                kind |= Access::STORAGE;
            }
        } else if is_texture {
            if self.stage.intersects(
                Stage::VERTEX
                    | Stage::FRAGMENT
                    | Stage::MESH
                    | Stage::COLOR_OUTPUT
                    | Stage::DEPTH_STENCIL
                    | Stage::PRESENT,
            ) {
                kind |= Access::SAMPLED;
            } else if self.stage.intersects(Stage::SHADER) {
                kind |= Access::SAMPLED | Access::STORAGE;
            }
        } else if self.stage.intersects(Stage::SHADER) {
            kind |= Access::STORAGE | Access::UNIFORM;
        }
        if kind.is_empty() {
            // Legacy fallback when stage does not determine kind.
            kind = if self.writes() {
                Access::STORAGE
            } else if is_texture {
                Access::SAMPLED
            } else {
                Access::STORAGE | Access::UNIFORM
            };
        }
        Self {
            access: self.access | kind,
            stage: self.stage,
        }
    }

    /// Union of access/stage bits; mixed kinds keep all bits, possibly
    /// failing [`Self::validate`] (internal aggregation; backends see all).
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        Self {
            access: self.access | other.access,
            stage: self.stage | other.stage,
        }
    }

    /// Validate: empty stage, no direction, or `SAMPLED|WRITE` is invalid.
    ///
    /// # Errors
    /// Returns the reason for an invalid combination.
    pub const fn validate(self) -> Result<(), &'static str> {
        if self.stage.is_empty() {
            return Err("usage stage must be non-empty");
        }
        if !self.access.intersects(Access::DIRECTION) {
            return Err("usage access must contain READ or WRITE");
        }
        if self.access.contains(Access::SAMPLED) && self.writes() {
            return Err("usage access must not combine SAMPLED with WRITE");
        }
        Ok(())
    }
}
