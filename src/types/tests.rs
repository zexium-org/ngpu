use super::*;

#[test]
fn test_color_from_rgb() {
    let color = Color::from_rgb(255, 128, 0);
    assert!((color.r - 1.0).abs() < 0.01);
    assert!((color.g - 0.502).abs() < 0.01);
    assert!((color.b - 0.0).abs() < 0.01);
    assert!((color.a - 1.0).abs() < 0.01);
}

#[test]
fn test_color_to_rgba8() {
    let color = Color {
        r: 1.0,
        g: 0.5,
        b: 0.0,
        a: 1.0,
    };
    let rgba = color.to_rgba8();
    assert_eq!(rgba[0], 255);
    assert_eq!(rgba[1], 127);
    assert_eq!(rgba[2], 0);
    assert_eq!(rgba[3], 255);
}

#[test]
fn test_color_constants() {
    assert_eq!(Color::BLACK.r, 0.0);
    assert_eq!(Color::WHITE.r, 1.0);
    assert_eq!(Color::RED.r, 1.0);
    assert_eq!(Color::RED.g, 0.0);
}

#[test]
fn test_texture_format_bytes_per_pixel() {
    assert_eq!(TextureFormat::R8Unorm.bytes_per_pixel(), 1);
    assert_eq!(TextureFormat::Rg8Unorm.bytes_per_pixel(), 2);
    assert_eq!(TextureFormat::Rgba8Unorm.bytes_per_pixel(), 4);
    assert_eq!(TextureFormat::Rgba16Float.bytes_per_pixel(), 8);
    assert_eq!(TextureFormat::Rgba32Float.bytes_per_pixel(), 16);
}

#[test]
fn test_vertex_format_size() {
    assert_eq!(VertexFormat::Float32.size(), 4);
    assert_eq!(VertexFormat::Float32x2.size(), 8);
    assert_eq!(VertexFormat::Float32x3.size(), 12);
    assert_eq!(VertexFormat::Float32x4.size(), 16);
}

#[test]
fn test_vertex2d_layout() {
    let layout = Vertex2D::layout();
    assert_eq!(layout.stride, 24);
    assert_eq!(layout.attributes.len(), 2);
    assert_eq!(layout.attributes[0].location, 0);
    assert_eq!(layout.attributes[1].location, 1);
}

#[test]
fn test_vertex2duv_layout() {
    let layout = Vertex2DUv::layout();
    assert_eq!(layout.stride, 16);
    assert_eq!(layout.attributes.len(), 2);
}

#[test]
fn test_buffer_flags() {
    let flags = BufferFlags::COPY_SRC | BufferFlags::COPY_DST;
    assert!(flags.contains(BufferFlags::COPY_SRC));
    assert!(flags.contains(BufferFlags::COPY_DST));
}

#[test]
fn test_buffer_kind_default() {
    assert_eq!(BufferKind::default(), BufferKind::Scattered);
}

#[test]
fn test_texture_kind_default() {
    assert_eq!(TextureKind::default(), TextureKind::Interpolated);
}

#[test]
fn test_index_format_size() {
    assert_eq!(IndexFormat::Uint16.size(), 2);
    assert_eq!(IndexFormat::Uint32.size(), 4);
}

#[test]
fn test_index_format_default() {
    assert_eq!(IndexFormat::default(), IndexFormat::Uint16);
}

#[test]
fn test_depth_format_has_stencil() {
    assert!(!DepthFormat::Depth16Unorm.has_stencil());
    assert!(!DepthFormat::Depth24Plus.has_stencil());
    assert!(DepthFormat::Depth24PlusStencil8.has_stencil());
    assert!(!DepthFormat::Depth32Float.has_stencil());
    assert!(DepthFormat::Depth32FloatStencil8.has_stencil());
}

#[test]
fn test_compare_function_default() {
    assert_eq!(CompareFunction::default(), CompareFunction::Less);
}

#[test]
fn test_depth_stencil_state_default() {
    let state = DepthStencilState::default();
    assert_eq!(state.format, DepthFormat::Depth24Plus);
    assert_eq!(state.depth_write, DepthWrite::Enabled);
    assert!(state.depth_write.enabled());
    assert_eq!(state.depth_compare, CompareFunction::Less);
}

#[test]
fn test_dispatch_shape_size() {
    assert_eq!(std::mem::size_of::<DispatchShape>(), 12);
}

#[test]
fn test_texture_flags() {
    let flags = TextureFlags::COPY_SRC | TextureFlags::COPY_DST;
    assert!(flags.contains(TextureFlags::COPY_SRC));
    assert!(flags.contains(TextureFlags::COPY_DST));
    assert!(!flags.contains(TextureFlags::RENDER_TARGET));
}

#[test]
fn test_address_mode_default() {
    assert_eq!(AddressMode::default(), AddressMode::ClampToEdge);
}

#[test]
fn test_filter_mode_default() {
    assert_eq!(FilterMode::default(), FilterMode::Nearest);
}

#[cfg(feature = "graphics")]
#[test]
fn test_surface_frames_in_flight_resolution() {
    let resolved = |present_mode, frames_in_flight| {
        SurfaceConfig {
            present_mode,
            frames_in_flight,
            ..SurfaceConfig::default()
        }
        .resolved_frames_in_flight()
        .get()
    };
    assert_eq!(resolved(PresentMode::Immediate, None), 1);
    assert_eq!(resolved(PresentMode::Fifo, None), 2);
    assert_eq!(resolved(PresentMode::Mailbox, None), 3);
    assert_eq!(resolved(PresentMode::Auto, None), 3);
    // An explicit value wins over the present-mode derivation.
    let explicit = std::num::NonZeroU32::new(5);
    assert_eq!(resolved(PresentMode::Immediate, explicit), 5);
    assert_eq!(resolved(PresentMode::Fifo, explicit), 5);
}

#[test]
fn test_sampler_desc_default() {
    let desc = SamplerDesc::default();
    assert_eq!(desc.address_mode_u, AddressMode::ClampToEdge);
    assert_eq!(desc.address_mode_v, AddressMode::ClampToEdge);
    assert_eq!(desc.address_mode_w, AddressMode::ClampToEdge);
    assert_eq!(desc.mag_filter, FilterMode::Nearest);
    assert_eq!(desc.min_filter, FilterMode::Nearest);
    assert_eq!(desc.mipmap_filter, FilterMode::Nearest);
    assert_eq!(desc.anisotropy, Anisotropy::DISABLED);
    assert_eq!(desc.anisotropy.get(), 1.0);
    assert!(desc.compare.is_none());
    assert_eq!(desc.lod, LodRange::DEFAULT);
    assert_eq!(desc.lod.min(), 0.0);
    assert_eq!(desc.lod.max(), 32.0);
}

#[test]
fn test_anisotropy_new() {
    assert_eq!(Anisotropy::default(), Anisotropy::DISABLED);
    assert_eq!(Anisotropy::new(1.0), Some(Anisotropy::DISABLED));
    assert_eq!(Anisotropy::new(0.5), Some(Anisotropy::DISABLED));
    assert_eq!(Anisotropy::new(8.0).map(Anisotropy::get), Some(8.0));
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -1.0] {
        assert_eq!(Anisotropy::new(invalid), None, "{invalid}");
    }
}

#[test]
fn test_lod_range_new() {
    assert_eq!(LodRange::default(), LodRange::DEFAULT);
    let lod = LodRange::new(1.0, 4.0).expect("valid range");
    assert_eq!((lod.min(), lod.max()), (1.0, 4.0));
    for (min, max) in [
        (-1.0, 32.0),
        (4.0, 2.0),
        (0.0, f32::INFINITY),
        (f32::NAN, 32.0),
        (0.0, f32::NAN),
    ] {
        assert_eq!(LodRange::new(min, max), None, "{min}..{max}");
    }
}
