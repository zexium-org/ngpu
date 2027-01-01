use super::super::utils;
use crate::types::{
    ColorTargetState, DepthStencilState, PrimitiveTopology, TextureFormat, VertexBufferLayout,
};

const fn vertex_format_tag(f: crate::types::VertexFormat) -> u8 {
    use crate::types::VertexFormat as V;
    match f {
        V::Float32 => 1,
        V::Float32x2 => 2,
        V::Float32x3 => 3,
        V::Float32x4 => 4,
        V::Uint32 => 5,
        V::Sint32 => 6,
        V::Uint8x4 => 7,
        V::Unorm8x4 => 8,
    }
}

const fn depth_format_tag(d: crate::types::DepthFormat) -> u8 {
    use crate::types::DepthFormat as D;
    match d {
        D::Depth16Unorm => 1,
        D::Depth24Plus => 2,
        D::Depth24PlusStencil8 => 3,
        D::Depth32Float => 4,
        D::Depth32FloatStencil8 => 5,
    }
}

const fn topology_tag(topology: PrimitiveTopology) -> u8 {
    use crate::types::PrimitiveTopology as T;
    match topology {
        T::PointList => 1,
        T::LineList => 2,
        T::LineStrip => 3,
        T::TriangleList => 4,
        T::TriangleStrip => 5,
    }
}

const fn texture_format_tag(f: TextureFormat) -> u8 {
    match f {
        TextureFormat::R8Unorm => 1,
        TextureFormat::Rg8Unorm => 2,
        TextureFormat::Rgba8UnormSrgb => 3,
        TextureFormat::Rgba8Unorm => 4,
        TextureFormat::Bgra8UnormSrgb => 5,
        TextureFormat::Bgra8Unorm => 6,
        TextureFormat::Rgba16Float => 7,
        TextureFormat::Rgba32Float => 8,
        TextureFormat::R16Unorm => 9,
        TextureFormat::Rg16Unorm => 10,
        TextureFormat::R32Float => 11,
    }
}

#[must_use]
pub(in crate::backend::dx12) fn fnv1a64(bytes: &[u8]) -> u64 {
    const OFFSET: u64 = 14_695_981_039_346_656_037;
    const PRIME: u64 = 1_099_511_628_211;
    let mut hash = OFFSET;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

#[must_use]
pub(in crate::backend::dx12) fn graphics_pso_key(
    vs: &[u8],
    fs: &[u8],
    vertex_layout: &VertexBufferLayout,
    topology: PrimitiveTopology,
    targets: &[ColorTargetState],
    depth_stencil: Option<&DepthStencilState>,
    samples: crate::types::SampleCount,
) -> u64 {
    let mut buf = Vec::new();
    buf.extend_from_slice(&samples.get().to_le_bytes());

    buf.extend_from_slice(vs);
    buf.push(0x01);
    buf.extend_from_slice(fs);
    buf.push(0x02);
    buf.extend_from_slice(&vertex_layout.stride.to_le_bytes());
    for attr in &vertex_layout.attributes {
        buf.extend_from_slice(&attr.location.to_le_bytes());
        buf.push(vertex_format_tag(attr.format));
        buf.extend_from_slice(&attr.offset.to_le_bytes());
    }
    buf.push(0x03);
    buf.push(topology_tag(topology));
    buf.extend_from_slice(&(utils::topology_type_to_d3d12(topology).0.to_le_bytes()));
    buf.push(0x04);
    buf.push(u8::try_from(targets.len()).unwrap_or(u8::MAX));
    for target in targets {
        buf.push(texture_format_tag(target.format.get()));
        buf.extend_from_slice(&(utils::format_to_dxgi(target.format.get()).0.to_le_bytes()));
        buf.push(target.write_mask.bits());
    }
    buf.push(0x05);
    if let Some(ds) = depth_stencil {
        buf.push(1);
        buf.push(depth_format_tag(ds.format));
        buf.extend_from_slice(&(utils::depth_format_to_dxgi(ds.format).0.to_le_bytes()));
        buf.push(u8::from(ds.depth_write.enabled()));
        buf.extend_from_slice(&(utils::compare_to_d3d12(ds.depth_compare).0.to_le_bytes()));
    } else {
        buf.push(0);
    }
    buf.push(0x06);
    for target in targets {
        if let Some(blend) = target.blend.state() {
            buf.push(1);
            for component in [blend.color, blend.alpha] {
                buf.extend_from_slice(
                    &utils::blend_factor_to_d3d12(component.src_factor, false)
                        .0
                        .to_le_bytes(),
                );
                buf.extend_from_slice(
                    &utils::blend_factor_to_d3d12(component.dst_factor, false)
                        .0
                        .to_le_bytes(),
                );
                buf.extend_from_slice(&utils::blend_op_to_d3d12(component.op).0.to_le_bytes());
            }
        } else {
            buf.push(0);
        }
    }

    fnv1a64(&buf)
}

#[must_use]
pub(in crate::backend::dx12) fn compute_pso_key(cs: &[u8]) -> u64 {
    let mut buf = Vec::with_capacity(cs.len() + 1);
    buf.push(0xaa);
    buf.extend_from_slice(cs);
    fnv1a64(&buf)
}
