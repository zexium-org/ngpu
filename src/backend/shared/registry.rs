//! Sharding shared by the three backends' handle registries.

/// Shard count exponent: 16 shards. A contention/memory heuristic,
/// not a correctness parameter: any count works because the index
/// is derived from this same constant, and each shard costs one
/// mutex plus its handle maps. Unmeasured; revisit only with a
/// contention profile.
const REGISTRY_SHARD_BITS: u32 = 4;

pub const REGISTRY_SHARD_COUNT: usize = 1 << REGISTRY_SHARD_BITS;

/// 2^64 / golden ratio: spreads consecutive handles across shards.
const SHARD_HASH_MULTIPLIER: u64 = 0x9E37_79B9_7F4A_7C15;

/// Shard index for `handle`: the hash's top bits, hence always
/// below [`REGISTRY_SHARD_COUNT`].
pub fn registry_shard_index(handle: u64) -> usize {
    let hash = handle.wrapping_mul(SHARD_HASH_MULTIPLIER) >> (u64::BITS - REGISTRY_SHARD_BITS);
    usize::try_from(hash).unwrap_or(0)
}
