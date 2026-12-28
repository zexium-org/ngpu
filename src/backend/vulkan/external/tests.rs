use super::image_format;
use crate::types::{ExternalPlane, TextureFormat};

fn planes(formats: &[TextureFormat]) -> Vec<ExternalPlane> {
    formats
        .iter()
        .map(|&format| ExternalPlane {
            width: 4,
            height: 2,
            format,
        })
        .collect()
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
