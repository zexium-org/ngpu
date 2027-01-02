use super::super::{
    AccelTable, Arc, BufferTable, CStr, ComputePipelineTable, Context, ContextHandle, ContextState,
    DeviceHandle, DeviceState, HashMap, HashSet, Mutex, MutexExt, PhysicalDeviceInfo,
    PipelineTable, RayTracingPipelineTable, RenderTargetTable, ResourceTables, Result, RwLock,
    SamplerTable, ShaderHandle, ShaderState, ShaderTable, StagingState, SurfaceHandle,
    TextureTable, VulkanState, api_log, c_char, debug_utils, device, shader, sys,
};

/// Serialises `vkCreateInstance`/`vkDestroyInstance`: both are implicitly
/// externally synchronized at the loader level, and concurrent calls are UB
/// (SIGSEGV on lavapipe) despite incidental driver locking.
pub(super) static VK_INSTANCE_LOCK: Mutex<()> = Mutex::new(());

/// Fragment reflection takes precedence; vertex is the fallback.
pub(super) fn render_reflection_data(
    shaders: &HashMap<ShaderHandle, ShaderState>,
    vertex_shader: ShaderHandle,
    fragment_shader: ShaderHandle,
) -> (
    Vec<Option<crate::types::ResourceCategory>>,
    Vec<Option<u32>>,
) {
    let preferred = shaders
        .get(&fragment_shader)
        .and_then(|s| s.reflection.as_ref())
        .filter(|r| !r.push_constant_categories.is_empty())
        .or_else(|| {
            shaders
                .get(&vertex_shader)
                .and_then(|s| s.reflection.as_ref())
        });
    preferred.map_or_else(
        || (Vec::new(), Vec::new()),
        |r| {
            (
                r.push_constant_categories.clone(),
                r.binding_element_strides.clone(),
            )
        },
    )
}

/// Highest API version used; may be lowered to match an older validation layer.
const VULKAN_TARGET_API: u32 = sys::vk_make_api_version(0, 1, 4, 0);

pub(super) fn vulkan_instance_validation_enabled(
    validation: crate::validation_env::Validation,
) -> bool {
    if validation.contains(crate::validation_env::Validation::GPU_API) {
        return true;
    }
    std::env::var("VK_INSTANCE_LAYERS")
        .is_ok_and(|layers| layers.contains("VK_LAYER_KHRONOS_validation"))
}

pub(super) fn layer_spec_version(entry: &sys::Library, layer_name: &[u8]) -> Option<u32> {
    let layers = unsafe { entry.enumerate_instance_layer_properties() }.ok()?;
    layers.into_iter().find_map(|layer| {
        let name = unsafe { CStr::from_ptr(layer.layerName.as_ptr()) };
        (name.to_bytes() == layer_name).then_some(layer.specVersion)
    })
}

const fn api_version_older(a: u32, b: u32) -> bool {
    let (am, an) = (sys::vk_api_version_major(a), sys::vk_api_version_minor(a));
    let (bm, bn) = (sys::vk_api_version_major(b), sys::vk_api_version_minor(b));
    am < bm || (am == bm && an < bn)
}

/// Clamped to the validation layer's spec version when it is enabled.
pub(super) fn instance_api_version(entry: &sys::Library, enable_validation: bool) -> u32 {
    let mut api = VULKAN_TARGET_API;
    if enable_validation
        && let Some(layer_ver) = layer_spec_version(entry, b"VK_LAYER_KHRONOS_validation")
        && api_version_older(layer_ver, api)
    {
        tracing::info!(
            "Vulkan instance apiVersion {}.{} to match Khronos validation (devices still require 1.4+)",
            sys::vk_api_version_major(layer_ver),
            sys::vk_api_version_minor(layer_ver),
        );
        api = sys::vk_make_api_version(
            0,
            sys::vk_api_version_major(layer_ver),
            sys::vk_api_version_minor(layer_ver),
            0,
        );
    }
    api
}

pub struct VulkanBackend {
    pub(super) state: VulkanState,
}

impl Drop for VulkanBackend {
    fn drop(&mut self) {
        tracing::info!(
            devices = self.state.devices.logical.len(),
            surfaces = self.state.resources.surfaces.len(),
            compute_fences = self.state.staging.compute_fences.lock_unpoisoned().len(),
            "VulkanBackend drop"
        );

        debug_utils::destroy_messenger(self.state.debug_utils.as_ref(), self.state.debug_messenger);
        self.state.debug_messenger = sys::DebugUtilsMessenger::NULL;
        self.state.debug_utils = None;

        if self.state.devices.logical.is_empty() && self.state.resources.surfaces.is_empty() {
            let _guard = VK_INSTANCE_LOCK.lock_unpoisoned();
            unsafe {
                self.state.instance.destroy_instance();
            }
            tracing::info!("vkDestroyInstance complete");
        } else {
            tracing::warn!(
                devices = self.state.devices.logical.len(),
                surfaces = self.state.resources.surfaces.len(),
                "skipped vkDestroyInstance with child devices/surfaces still live (cleanup order bug?)"
            );
        }

        if !std::thread::panicking() {
            let outcome =
                debug_utils::fail_if_validation_fatal(self.state.validation_sink.as_ref());
            if let Err(e) = &outcome {
                tracing::error!("{e:#}");
            }
            debug_assert!(outcome.is_ok(), "{outcome:?}");
        }
    }
}

pub(super) fn instance_extension_names(entry: &sys::Library) -> Result<HashSet<String>> {
    let props = unsafe { entry.enumerate_instance_extension_properties(None) }
        .context("Failed to enumerate Vulkan instance extensions")?;
    Ok(props
        .iter()
        .map(|ext| {
            unsafe { CStr::from_ptr(ext.extensionName.as_ptr()) }
                .to_string_lossy()
                .into_owned()
        })
        .collect())
}

pub(super) fn push_advertised_surface_extensions(
    extensions: &mut Vec<*const c_char>,
    available: &HashSet<String>,
) -> bool {
    let surface = c"VK_KHR_surface";
    let platform = if cfg!(target_os = "windows") {
        c"VK_KHR_win32_surface"
    } else if cfg!(target_os = "linux") {
        c"VK_KHR_wayland_surface"
    } else if cfg!(target_os = "android") {
        c"VK_KHR_android_surface"
    } else {
        return false;
    };
    let surface_name = surface.to_string_lossy();
    let platform_name = platform.to_string_lossy();
    if available.contains(surface_name.as_ref()) && available.contains(platform_name.as_ref()) {
        extensions.push(surface.as_ptr());
        extensions.push(platform.as_ptr());
        true
    } else {
        tracing::info!(
            "instance extensions {surface_name} and {platform_name} are not both available; \
             creating a headless Vulkan instance (presentation needs both)"
        );
        false
    }
}

pub(super) struct CreatedInstance {
    pub(super) instance: sys::Instance,
    pub(super) surface_extensions: bool,
    pub(super) validation_sink: Option<Arc<debug_utils::ValidationSink>>,
    pub(super) debug_utils: Option<sys::ext::DebugUtils>,
    pub(super) debug_messenger: sys::DebugUtilsMessenger,
}

pub(super) fn warn_ambient_validation_layers() {
    static WARNED: std::sync::Once = std::sync::Once::new();
    WARNED.call_once(|| {
        tracing::warn!(
            target: "ngpu::validation",
            "VK_INSTANCE_LAYERS enables VK_LAYER_KHRONOS_validation for every Vulkan \
             instance, including ones created without GPU API validation"
        );
    });
}

pub(super) fn create_vulkan_instance(
    entry: &sys::Library,
    validation: crate::validation_env::Validation,
    enable_validation: bool,
) -> Result<CreatedInstance> {
    let app_info = sys::vk_struct!(sys::VkApplicationInfo {
        pApplicationName: (c"ngpu").as_ptr(),
        applicationVersion: sys::vk_make_api_version(0, 0, 1, 0),
        pEngineName: (c"ngpu").as_ptr(),
        engineVersion: sys::vk_make_api_version(0, 0, 1, 0),
        apiVersion: instance_api_version(entry, enable_validation)
    });

    let advertised = instance_extension_names(entry)?;
    let mut extensions: Vec<*const c_char> = Vec::new();
    let surface_extensions = push_advertised_surface_extensions(&mut extensions, &advertised);

    let mut enabled_layers: Vec<*const c_char> = Vec::new();
    if enable_validation {
        tracing::info!("Vulkan validation layers ENABLED");
        extensions.push(c"VK_EXT_debug_utils".as_ptr());
        enabled_layers.push(c"VK_LAYER_KHRONOS_validation".as_ptr());
    }

    if let Some(layer) = api_log::configure_and_layer(entry) {
        enabled_layers.push(layer);
    }

    let validation_sink = enable_validation.then(|| {
        Arc::new(debug_utils::ValidationSink::new(
            validation.contains(crate::validation_env::Validation::FATAL),
        ))
    });
    let mut debug_ci = validation_sink
        .as_ref()
        .map(|sink| debug_utils::messenger_create_info(debug_utils::sink_user_data(sink)));

    let create_info = sys::chain!(sys::vk_struct!(sys::VkInstanceCreateInfo {
        pApplicationInfo: &raw const app_info,
        enabledExtensionCount: sys::slice_len(&extensions),
        ppEnabledExtensionNames: sys::slice_ptr(&extensions).cast(),
        enabledLayerCount: sys::slice_len(&enabled_layers),
        ppEnabledLayerNames: sys::slice_ptr(&enabled_layers).cast()
    }));
    let create_info = match debug_ci.as_mut() {
        Some(debug_ci) => create_info.push(debug_ci),
        None => create_info,
    };

    let instance = {
        let _guard = VK_INSTANCE_LOCK.lock_unpoisoned();
        unsafe { entry.create_instance(&create_info) }
            .context("Failed to create Vulkan instance")?
    };

    let (debug_utils, debug_messenger) = if let Some(debug_ci) = debug_ci.as_ref() {
        let created = sys::ext::DebugUtils::new(&instance, None)
            .context("Failed to load VK_EXT_debug_utils")
            .and_then(|loader| {
                let messenger = unsafe { loader.create_debug_utils_messenger(debug_ci) }
                    .context("vkCreateDebugUtilsMessengerEXT")?;
                Ok((loader, messenger))
            });
        match created {
            Ok((loader, messenger)) => {
                tracing::info!("Vulkan instance created with validation layers + debug messenger");
                (Some(loader), messenger)
            }
            Err(e) => {
                let _guard = VK_INSTANCE_LOCK.lock_unpoisoned();
                unsafe {
                    instance.destroy_instance();
                }
                return Err(e);
            }
        }
    } else {
        (None, sys::DebugUtilsMessenger::NULL)
    };

    Ok(CreatedInstance {
        instance,
        surface_extensions,
        validation_sink,
        debug_utils,
        debug_messenger,
    })
}

pub(super) fn enumerate_compatible_physical_devices(
    instance: &sys::Instance,
) -> Result<Vec<PhysicalDeviceInfo>> {
    let physical_devices_raw = unsafe { instance.enumerate_physical_devices() }
        .context("Failed to enumerate physical devices")?;

    let mut adapter_id = 0u32;
    let mut rejected: Vec<String> = Vec::new();
    let physical_devices: Vec<PhysicalDeviceInfo> = physical_devices_raw
        .into_iter()
        .filter_map(|handle| {
            let properties = unsafe { instance.get_physical_device_properties(handle) };
            let major = sys::vk_api_version_major(properties.apiVersion);
            let minor = sys::vk_api_version_minor(properties.apiVersion);
            let name = unsafe { CStr::from_ptr(properties.deviceName.as_ptr()) };

            if major > 1 || (major == 1 && minor >= 4) {
                let id = adapter_id;
                adapter_id += 1;
                let pdev_features = unsafe { instance.get_physical_device_features(handle) };
                let supports_sparse =
                    pdev_features.sparseBinding != 0 && pdev_features.sparseResidencyBuffer != 0;
                let rt_mesh = device::query_rt_mesh_features(instance, handle);
                tracing::info!(
                    "  [{}] {} ({:?}) - Vulkan {}.{}; ray_query={} rt_pipe={} mesh={} task={}",
                    id,
                    name.to_string_lossy(),
                    properties.deviceType,
                    major,
                    minor,
                    rt_mesh.ray_tracing.ray_query,
                    rt_mesh.ray_tracing.pipelines,
                    rt_mesh.mesh.mesh_shaders,
                    rt_mesh.mesh.amplification_shaders
                );
                Some(PhysicalDeviceInfo {
                    handle,
                    properties,
                    adapter_id: id,
                    supports_sparse_buffer: supports_sparse,
                    vk_timestamp_compute_and_graphics: properties
                        .limits
                        .timestampComputeAndGraphics
                        != 0,
                    vk_timestamp_period_ns: properties.limits.timestampPeriod,
                    rt_mesh,
                    external_texture: device::query_external_texture(instance, handle),
                    subgroup_width: device::query_subgroup_width(instance, handle),
                    sample_support: device::query_sample_support(instance, handle),
                    limits: device::query_device_limits(
                        instance,
                        handle,
                        &properties,
                        &pdev_features,
                        rt_mesh,
                    ),
                })
            } else {
                rejected.push(format!("{}: {}.{}", name.to_string_lossy(), major, minor));
                None
            }
        })
        .collect();

    if !rejected.is_empty() {
        tracing::info!("Skipped sub-1.4 devices: [{}]", rejected.join(", "));
    }

    tracing::info!(
        "Found {} Vulkan 1.4+ physical devices",
        physical_devices.len()
    );

    if physical_devices.is_empty() {
        anyhow::bail!(
            "Ngpu requires Vulkan 1.4+, but no compatible devices found. Rejected: [{}]",
            rejected.join(", ")
        );
    }
    Ok(physical_devices)
}

impl VulkanBackend {
    pub fn with_validation(validation: crate::validation_env::Validation) -> Result<Self> {
        tracing::info!("Initializing Vulkan backend");

        let entry = sys::Library::load().context("Failed to load Vulkan library")?;

        let instance_version = unsafe { entry.try_enumerate_instance_version() }
            .context("Failed to enumerate instance version")?
            .unwrap_or(sys::VK_API_VERSION_1_0);

        let major = sys::vk_api_version_major(instance_version);
        let minor = sys::vk_api_version_minor(instance_version);
        tracing::info!("Vulkan loader version: {}.{}", major, minor);

        let enable_validation = vulkan_instance_validation_enabled(validation);
        if enable_validation && !validation.contains(crate::validation_env::Validation::GPU_API) {
            warn_ambient_validation_layers();
        }

        let created = create_vulkan_instance(&entry, validation, enable_validation)?;
        // The instance and messenger are not yet owned by a `VulkanBackend`
        // (whose `Drop` destroys them), so tear both down if either step
        // below fails instead of leaking them.
        let setup = (|| -> Result<_> {
            let physical_devices = enumerate_compatible_physical_devices(&created.instance)?;
            let slang_compiler =
                crate::slang::SlangCompiler::new().context("Failed to create Slang compiler")?;
            Ok((physical_devices, slang_compiler))
        })();
        let (physical_devices, slang_compiler) = match setup {
            Ok(pair) => pair,
            Err(e) => {
                debug_utils::destroy_messenger(
                    created.debug_utils.as_ref(),
                    created.debug_messenger,
                );
                let _guard = VK_INSTANCE_LOCK.lock_unpoisoned();
                unsafe {
                    created.instance.destroy_instance();
                }
                return Err(e);
            }
        };

        let state = VulkanState {
            validation,
            instance: created.instance,
            physical_devices,
            devices: DeviceState {
                logical: HashMap::new(),
                next_handle: DeviceHandle::from_raw(1),
                owners: HashMap::new(),
            },
            contexts: ContextState {
                map: Arc::new(RwLock::new(HashMap::new())),
                next_id: ContextHandle::from_raw(1),
            },
            resources: ResourceTables {
                buffers: Arc::new(RwLock::new(BufferTable::new())),
                shaders: Arc::new(RwLock::new(ShaderTable::new())),
                pipelines: Arc::new(RwLock::new(PipelineTable::new())),
                compute_pipelines: Arc::new(RwLock::new(ComputePipelineTable::new())),
                rt_pipelines: Arc::new(RwLock::new(RayTracingPipelineTable::new())),
                render_targets: Arc::new(RwLock::new(RenderTargetTable::new())),
                surfaces: HashMap::new(),
                next_surface_handle: SurfaceHandle::from_raw(1),
                textures: Arc::new(RwLock::new(TextureTable::new())),
                samplers: Arc::new(RwLock::new(SamplerTable::new())),
                accels: Arc::new(RwLock::new(AccelTable::new())),
            },
            staging: StagingState {
                compute_fences: Arc::new(Mutex::new(HashMap::new())),
            },
            slang_compiler,
            enable_validation,
            debug_utils: created.debug_utils,
            debug_messenger: created.debug_messenger,
            validation_sink: created.validation_sink,
            surface_extensions: created.surface_extensions,
        };

        Ok(Self { state })
    }

    pub(super) fn with_validation_errors<T>(&self, result: Result<T>) -> Result<T> {
        debug_utils::combine_validation(self.state.validation_sink.as_ref(), result)
    }

    pub(super) fn ensure_shader_stage_compiled(
        &self,
        shader_handle: ShaderHandle,
        stage: crate::slang::SlangStage,
    ) -> Result<sys::ShaderModule> {
        shader::ensure_stage_compiled(
            &self.state.slang_compiler,
            &self.state.devices.logical,
            &self.state.resources.shaders,
            shader_handle,
            stage,
        )
    }
}
