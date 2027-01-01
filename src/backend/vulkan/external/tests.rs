use super::image_format;
use super::validate::validate_planes;
use crate::types::{DmaBufPlane, ExternalPlane, TextureFormat};

fn planes(formats: &[TextureFormat]) -> Vec<ExternalPlane> {
    formats
        .iter()
        .map(|&format| ExternalPlane {
            width: crate::types::nonzero_u32::<4>(),
            height: crate::types::nonzero_u32::<2>(),
            format,
        })
        .collect()
}

const fn plane(width: u32, height: u32, format: TextureFormat) -> ExternalPlane {
    ExternalPlane {
        width: match std::num::NonZeroU32::new(width) {
            Some(w) => w,
            None => std::num::NonZeroU32::MIN,
        },
        height: match std::num::NonZeroU32::new(height) {
            Some(h) => h,
            None => std::num::NonZeroU32::MIN,
        },
        format,
    }
}

const fn memory(fd_index: usize, offset: u64, row_pitch: u64) -> DmaBufPlane {
    DmaBufPlane {
        fd_index,
        offset,
        row_pitch,
    }
}

#[test]
fn multiplanar_formats_map_to_vulkan() {
    use crate::backend::vulkan::sys::VkFormat;
    assert_eq!(
        image_format(&planes(&[TextureFormat::R8Unorm, TextureFormat::Rg8Unorm])).expect("nv12"),
        VkFormat::FORMAT_G8_B8R8_2PLANE_420_UNORM
    );
    assert_eq!(
        image_format(&planes(&[
            TextureFormat::R16Unorm,
            TextureFormat::Rg16Unorm
        ]))
        .expect("p010"),
        VkFormat::FORMAT_G16_B16R16_2PLANE_420_UNORM
    );
    assert!(
        image_format(&planes(&[
            TextureFormat::Rg8Unorm,
            TextureFormat::Rgba8Unorm
        ]))
        .is_err()
    );
}

#[test]
fn odd_nv12_uses_ceil_chroma() {
    let planes = [
        plane(5, 3, TextureFormat::R8Unorm),
        plane(3, 2, TextureFormat::Rg8Unorm),
    ];
    // Y: pitch 8, rows at 0/8/16, end 21. UV: pitch 8 at 24, end 38.
    let memory = [memory(0, 0, 8), memory(0, 24, 8)];
    let validated = validate_planes(&planes, &memory, &[64]).expect("odd nv12");
    assert!(!validated.disjoint);
    assert_eq!(validated.ends, [Some(21), Some(38)]);

    let floored = [
        plane(5, 3, TextureFormat::R8Unorm),
        plane(2, 1, TextureFormat::Rg8Unorm),
    ];
    assert!(validate_planes(&floored, &memory, &[64]).is_err());
}

#[test]
fn rejects_plane_count_and_missing_memory() {
    // Zero extent is unrepresentable (`NonZeroU32` plane dimensions).
    assert!(validate_planes(&[], &[memory(0, 0, 4)], &[64]).is_err());
    let four = [plane(2, 2, TextureFormat::R8Unorm); 4];
    assert!(validate_planes(&four, &[memory(0, 0, 4); 4], &[64]).is_err());
    let missing_memory = [plane(2, 2, TextureFormat::R8Unorm)];
    assert!(validate_planes(&missing_memory, &[], &[64]).is_err());
}

#[test]
fn rejects_pitch_overflow_and_fd_overrun() {
    let planes = [plane(4, 2, TextureFormat::Rgba8Unorm)]; // 16-byte rows
    assert!(validate_planes(&planes, &[memory(0, 0, 15)], &[64]).is_err());
    assert!(validate_planes(&planes, &[memory(0, 0, 0)], &[64]).is_err());
    // End 48 > fd 47.
    assert!(validate_planes(&planes, &[memory(0, 16, 16)], &[47]).is_err());
    assert!(validate_planes(&planes, &[memory(0, 16, 16)], &[48]).is_ok());
    // pitch * (height - 1) overflows.
    let tall = [plane(4, 3, TextureFormat::Rgba8Unorm)];
    assert!(validate_planes(&tall, &[memory(0, 0, u64::MAX)], &[u64::MAX]).is_err());
    // offset + rows overflows.
    assert!(validate_planes(&planes, &[memory(0, u64::MAX - 8, 16)], &[u64::MAX]).is_err());
    // Missing fd.
    assert!(validate_planes(&planes, &[memory(1, 0, 16)], &[64]).is_err());
}

#[test]
fn rejects_overlap_within_one_fd_only() {
    let planes = [
        plane(4, 2, TextureFormat::R8Unorm),
        plane(2, 1, TextureFormat::Rg8Unorm),
    ];
    // Y occupies [0, 8); UV starting inside it overlaps.
    let overlapping = [memory(0, 0, 4), memory(0, 4, 4)];
    assert!(validate_planes(&planes, &overlapping, &[64]).is_err());
    // Same ranges on different fds are disjoint, not overlapping.
    let separate = [memory(0, 0, 4), memory(1, 0, 4)];
    let validated = validate_planes(&planes, &separate, &[64, 64]).expect("disjoint");
    assert!(validated.disjoint);
}

#[test]
fn mixed_fd_indices_are_fully_disjoint() {
    let planes = [
        plane(4, 2, TextureFormat::R8Unorm),
        plane(2, 1, TextureFormat::R8Unorm),
        plane(2, 1, TextureFormat::R8Unorm),
    ];
    // Two planes share fd 0, one differs: still disjoint overall.
    let memory = [memory(0, 0, 4), memory(0, 8, 2), memory(1, 0, 2)];
    let validated = validate_planes(&planes, &memory, &[64, 64]).expect("mixed");
    assert!(validated.disjoint);
}

#[test]
fn aux_plane_has_no_declared_end_and_skips_overlap() {
    let planes = [
        plane(4, 2, TextureFormat::R8Unorm),
        plane(2, 1, TextureFormat::Rg8Unorm),
    ];
    // Aux plane past the format planes may reuse offsets; only the
    // driver layout check bounds it.
    let with_aux = [memory(0, 0, 4), memory(0, 8, 4), memory(0, 0, 4)];
    let validated = validate_planes(&planes, &with_aux, &[64]).expect("aux");
    assert_eq!(validated.ends, [Some(8), Some(12), None]);
    // More than four memory planes is rejected.
    let five = [memory(0, 0, 4); 5];
    assert!(validate_planes(&planes, &five, &[64]).is_err());
}
