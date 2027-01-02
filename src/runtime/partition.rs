/// Deterministic in schedule shape alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputePartitionSplit {
    /// One submission per partition.
    None,
    /// Split at the wave boundary with most barriered resources.
    BarrierCost,
    /// Commit a short head early; chunks grow by `growth`x from `head` nodes.
    /// Remainder under `head` joins the last chunk; under `2*head` stays whole.
    EncodeOverlap {
        /// Nodes in the first (head) chunk, committed early.
        head: std::num::NonZeroU32,
        /// Each following chunk is this many times the previous size.
        growth: std::num::NonZeroU32,
    },
}

impl ComputePartitionSplit {
    /// Default [`Self::EncodeOverlap`] preset.
    pub const ENCODE_OVERLAP_DEFAULT: Self = Self::EncodeOverlap {
        head: crate::types::nonzero_u32::<8>(),
        growth: crate::types::nonzero_u32::<2>(),
    };

    pub(super) fn parse(v: &str) -> Option<Self> {
        match v {
            "none" => Some(Self::None),
            "barrier" => Some(Self::BarrierCost),
            "overlap" => Some(Self::ENCODE_OVERLAP_DEFAULT),
            _ => {
                let (head, growth) = v.strip_prefix("overlap:")?.split_once(',')?;
                Some(Self::EncodeOverlap {
                    head: std::num::NonZeroU32::new(head.trim().parse().ok()?)?,
                    growth: std::num::NonZeroU32::new(growth.trim().parse().ok()?)?,
                })
            }
        }
    }
}

/// Env value wins when it parses; unrecognized is logged once, ignored.
/// Fixed at runtime creation (plans cache against it).
pub(super) fn resolve_compute_partition_split(
    backend: ComputePartitionSplit,
    requested: Option<ComputePartitionSplit>,
) -> ComputePartitionSplit {
    let env = std::env::var("NGPU_PARTITION_SPLIT").ok();
    select_compute_partition_split(backend, requested, env.as_deref())
}

pub(super) fn select_compute_partition_split(
    backend: ComputePartitionSplit,
    requested: Option<ComputePartitionSplit>,
    env: Option<&str>,
) -> ComputePartitionSplit {
    let fallback = requested.unwrap_or(backend);
    let Some(value) = env else {
        return fallback;
    };
    ComputePartitionSplit::parse(value).unwrap_or_else(|| {
        tracing::warn!(
            %value,
            "unrecognized NGPU_PARTITION_SPLIT; using the runtime's partition split"
        );
        fallback
    })
}
