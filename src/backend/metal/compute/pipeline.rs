use super::{
    ComputePipelineHandle, ComputePipelineState, Context, DeviceHandle, MTLDevice, MTLFunction,
    MTLLibrary, MetalState, Result, ShaderHandle, SlangStage, mtl, parse_numthreads,
};

/// Unique pipeline names in first-appearance order, plus dispatch count.
pub(in super::super) fn summarise_commands<'a>(
    commands: impl Iterator<Item = &'a super::super::super::GpuCommand>,
) -> (usize, Vec<&'a str>) {
    let mut dispatch_count = 0usize;
    let mut pipeline_names: Vec<&'a str> = Vec::new();
    let mut pending_label: Option<&str> = None;
    for cmd in commands {
        match cmd {
            super::super::super::GpuCommand::SetPipeline(_) => {
                pending_label = None;
            }
            super::super::super::GpuCommand::Dispatch { label, .. }
            | super::super::super::GpuCommand::DispatchIndirect { label, .. }
            | super::super::super::GpuCommand::DispatchBatch { label, .. } => {
                dispatch_count += match cmd {
                    super::super::super::GpuCommand::DispatchBatch { count, .. } => *count as usize,
                    _ => 1,
                };
                if let Some(name) = label.as_deref().or(pending_label)
                    && !pipeline_names.contains(&name)
                {
                    pipeline_names.push(name);
                }
                pending_label = None;
            }
            _ => {}
        }
    }
    (dispatch_count, pipeline_names)
}

pub(in super::super) fn create(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    compute_shader: ShaderHandle,
    debug_name: Option<&str>,
) -> Result<ComputePipelineHandle> {
    super::super::shader::ensure_stage_compiled(state, compute_shader, SlangStage::Compute)?;

    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;

    let shader = state
        .resources
        .shaders
        .get(&compute_shader)
        .context("Invalid compute shader")?;

    // No invented workgroup: dispatch geometry must match the
    // shader's `[numthreads]`, so an unparseable annotation fails
    // pipeline creation instead of silently dispatching wrong.
    let workgroup_size = parse_numthreads(&shader.slang_source).ok_or_else(|| {
        anyhow::anyhow!(
            "could not parse [numthreads] annotation for compute shader {compute_shader}"
        )
    })?;

    let library = shader
        .compute_library
        .as_ref()
        .context("compute library must be compiled before pipeline creation")?;

    let shader_debug_name =
        debug_name.map_or_else(|| format!("compute_shader#{compute_shader}"), str::to_owned);

    library.setLabel(Some(&mtl::NSString::from_str(&shader_debug_name)));

    let function = library
        .newFunctionWithName(&mtl::NSString::from_str("cs_main"))
        .ok_or_else(|| anyhow::anyhow!("newFunctionWithName returned nil"))
        .map_err(|e| anyhow::anyhow!("Failed to get compute function: {e}"))?;
    function.setLabel(Some(&mtl::NSString::from_str(&shader_debug_name)));

    let desc = mtl::MTLComputePipelineDescriptor::new();
    desc.setLabel(Some(&mtl::NSString::from_str(&shader_debug_name)));
    desc.setComputeFunction(Some(function.as_ref()));
    let pipeline = logical_device
        .device
        .newComputePipelineStateWithDescriptor_options_reflection_error(
            &desc,
            mtl::MTLPipelineOption::None,
            None,
        )
        .map_err(|e| anyhow::anyhow!("Failed to create compute pipeline: {e}"))?;

    {
        use mtl::MTLComputePipelineState as _;
        let [x, y, z] = workgroup_size;
        super::super::pipeline::validate_threadgroup(
            mtl::MTLSize {
                width: x as usize,
                height: y as usize,
                depth: z as usize,
            },
            mtl::u64_from_ns(pipeline.maxTotalThreadsPerThreadgroup()),
            "compute",
        )?;
    }

    let handle = state.resources.next_compute_pipeline_handle;
    state.resources.next_compute_pipeline_handle += 1;

    let (cats, strides) = state
        .resources
        .shaders
        .get(&compute_shader)
        .and_then(|s| s.reflection.as_ref())
        .map_or_default(|r| {
            (
                r.push_constant_categories.clone(),
                r.binding_element_strides.clone(),
            )
        });

    state.resources.compute_pipelines.insert(
        handle,
        ComputePipelineState {
            device_handle,
            pipeline,
            workgroup_size,
            push_constant_categories: cats,
            binding_element_strides: strides,
            shader_debug_name,
        },
    );

    tracing::debug!(
        "Created compute pipeline (handle={}, workgroup_size={:?})",
        handle,
        workgroup_size
    );
    Ok(handle)
}

pub(in super::super) fn destroy(state: &mut MetalState, pipeline_handle: ComputePipelineHandle) {
    state.resources.compute_pipelines.remove(&pipeline_handle);
}
