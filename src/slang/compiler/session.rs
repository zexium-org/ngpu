use super::session_desc::SessionDescInputs;
use super::{
    Arc, CStr, CString, CompiledShaderWithReflection, Context, IGlobalSession, ISession, MutexExt,
    OptimizationLevel, OwnedLayoutCheck, Result, SLANG_FLOATING_POINT_MODE_PRECISE,
    SLANG_OPTIMIZATION_LEVEL_HIGH, SLANG_OPTIMIZATION_LEVEL_MAXIMAL, SLANG_OPTIMIZATION_LEVEL_NONE,
    SLANG_PROCESS_LOCK, SessionDesc, ShaderTarget, SlangCompileRequest, SlangGlobalSessionDesc,
    SlangLibrary, SlangSourceLanguage, SlangStage, global_session_create_session,
    global_session_find_profile, global_session_release, ngpu_event, ngpu_span, ptr,
    session_create_compile_request, session_release, slang_succeeded,
};

pub struct SlangCompiler {
    pub(super) library: Arc<SlangLibrary>,
    pub(super) global_session: *mut IGlobalSession,
    pub(super) shader_disk_cache: std::sync::Mutex<crate::shader_cache::ShaderBytecodeDiskCache>,
}

// SlangCompiler is Send + Sync because each compilation creates its own request
unsafe impl Send for SlangCompiler {}
unsafe impl Sync for SlangCompiler {}

impl SlangCompiler {
    /// Create a new Slang compiler instance.
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    pub fn new() -> Result<Self> {
        let _span = ngpu_span!("slang.compiler.init").entered();

        let _guard = SLANG_PROCESS_LOCK.lock_unpoisoned();

        let library = Arc::new(SlangLibrary::load()?);

        // Create global session using the new COM API
        let mut global_session: *mut IGlobalSession = ptr::null_mut();
        let global_desc = SlangGlobalSessionDesc::default();
        tracing::debug!(
            "Creating global session with desc size: {}",
            std::mem::size_of::<SlangGlobalSessionDesc>()
        );
        let result = unsafe {
            (library.create_global_session)(&raw const global_desc, &raw mut global_session)
        };

        if !slang_succeeded(result) || global_session.is_null() {
            return Err(crate::error::NgpuError::from_backend(anyhow::anyhow!(
                "Failed to create Slang global session (result={result}, ptr={global_session:?})"
            )));
        }
        tracing::debug!("Global session created: {:?}", global_session);

        ngpu_event!("slang.session.create", success = true);
        tracing::info!("Slang compiler initialized");

        Ok(Self {
            library,
            global_session,
            shader_disk_cache: std::sync::Mutex::new(
                crate::shader_cache::ShaderBytecodeDiskCache::new_load_or_empty(),
            ),
        })
    }

    /// Persist any newly compiled shader bytecode entries to disk immediately.
    pub(crate) fn flush_disk_cache(&self) {
        self.shader_disk_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .flush_to_disk_best_effort();
    }

    /// Compile with reflection data.
    ///
    /// Returns both the compiled shader and reflection information about
    /// `ParameterBlocks`, which is needed to properly set up argument buffers.
    ///
    /// Target-specific preprocessor defines (`__SPIRV__`, `__DX12__`, `__METAL__`) are applied
    /// automatically (same as [`Self::compile_bindless_with_reflection_and_defines`] with no
    /// extra defines).
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    pub fn compile_bindless_with_reflection(
        &self,
        source: &str,
        target: ShaderTarget,
        entry_points: &[(&str, SlangStage)],
        search_paths: &[&str],
    ) -> Result<CompiledShaderWithReflection> {
        self.compile_bindless_with_reflection_and_defines(
            source,
            target,
            entry_points,
            search_paths,
            &[],
            &[],
            OptimizationLevel::Default,
        )
    }

    /// Like [`Self::compile_bindless_with_reflection`] but with extra preprocessor defines.
    ///
    /// Extra defines are merged with target-specific defines (e.g. `__SPIRV__`, `__DX12__`).
    /// Use for shader variants like `msaa`, `msaa8`, `msaa16`.
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    #[expect(clippy::too_many_arguments)] // layout_checks + defines + paths are all required at call sites
    pub fn compile_bindless_with_reflection_and_defines(
        &self,
        source: &str,
        target: ShaderTarget,
        entry_points: &[(&str, SlangStage)],
        search_paths: &[&str],
        extra_defines: &[(&str, &str)],
        layout_checks: &[OwnedLayoutCheck],
        optimization_level: OptimizationLevel,
    ) -> Result<CompiledShaderWithReflection> {
        let mut defines = Self::bindless_defines_for_target(target);
        defines.extend_from_slice(extra_defines);
        self.compile_with_reflection(
            source,
            target,
            entry_points,
            search_paths,
            &defines,
            layout_checks,
            optimization_level,
        )
    }

    /// Get preprocessor defines for the given target.
    pub(super) fn bindless_defines_for_target(
        target: ShaderTarget,
    ) -> Vec<(&'static str, &'static str)> {
        match target {
            ShaderTarget::Spirv => vec![("__SPIRV__", "1")],
            ShaderTarget::Dxil => vec![("__DX12__", "1")],
            ShaderTarget::Metal => vec![("__METAL__", "1")],
            ShaderTarget::Wgsl => vec![("__WGSL__", "1")],
            ShaderTarget::Ptx | ShaderTarget::CudaSource => vec![("__CUDA__", "1")],
        }
    }

    /// Shared session + compile path; invokes `f` with the live compile request after `spCompile` succeeds.
    ///
    /// `source` must be the effective Slang translation-unit text (after
    /// [`super::super::virtual_main::effective_slang_source_for_compile`] when applicable). Virtual-main
    /// rewriting is not applied here so it runs once per logical compile.
    #[expect(clippy::too_many_arguments)]
    pub(super) fn with_compiled_request<R>(
        &self,
        source: &str,
        target: ShaderTarget,
        entry_points: &[(&str, SlangStage)],
        search_paths: &[&str],
        defines: &[(&str, &str)],
        optimization_level: OptimizationLevel,
        f: impl FnOnce(&Self, *mut SlangCompileRequest, i32) -> Result<R>,
    ) -> Result<R> {
        let _guard = SLANG_PROCESS_LOCK.lock_unpoisoned();

        // `desc_inputs` owns the strings referenced by the session descriptor and outlives the session.
        let desc_inputs = SessionDescInputs::new(search_paths, defines)?;
        let session = self.create_session(&desc_inputs)?;
        let request = self.create_compile_request(*session)?;

        let target_index = self.add_codegen_target(*request, target)?;
        self.add_source_and_entry_points(*request, source, entry_points)?;
        self.apply_optimization_level(*request, optimization_level);
        self.run_compile(*request)?;

        f(self, *request, target_index)
    }

    /// Creates a session from `desc_inputs`; the guard releases the session when dropped.
    pub(super) fn create_session(
        &self,
        desc_inputs: &SessionDescInputs,
    ) -> Result<scopeguard::ScopeGuard<*mut ISession, impl FnOnce(*mut ISession)>> {
        let session_desc = desc_inputs.session_desc()?;
        tracing::debug!(
            "Creating session with {} macros, SessionDesc size: {}",
            desc_inputs.macros.len(),
            std::mem::size_of::<SessionDesc>()
        );
        let mut session: *mut ISession = ptr::null_mut();
        let result = unsafe {
            global_session_create_session(
                self.global_session,
                &raw const session_desc,
                &raw mut session,
            )
        };
        if !slang_succeeded(result) || session.is_null() {
            return Err(crate::error::NgpuError::from_backend(anyhow::anyhow!(
                "Failed to create Slang session with preprocessor defines (result={result}, ptr={session:?})"
            )));
        }
        tracing::debug!("Session with defines created: {:?}", session);

        Ok(scopeguard::guard(session, |s| {
            unsafe { session_release(s) };
        }))
    }

    /// Creates a compile request on `session`; the guard destroys the request when dropped.
    ///
    /// The request must not outlive `session`.
    pub(super) fn create_compile_request(
        &self,
        session: *mut ISession,
    ) -> Result<
        scopeguard::ScopeGuard<*mut SlangCompileRequest, impl FnOnce(*mut SlangCompileRequest)>,
    > {
        let mut request: *mut SlangCompileRequest = ptr::null_mut();
        let result = unsafe { session_create_compile_request(session, &raw mut request) };
        if !slang_succeeded(result) || request.is_null() {
            return Err(crate::error::NgpuError::from_backend(anyhow::anyhow!(
                "Failed to create Slang compile request (result={result}, ptr={request:?})"
            )));
        }
        tracing::debug!("Compile request created: {:?}", request);

        let library = self.library.clone();
        Ok(scopeguard::guard(request, move |req| {
            unsafe { (library.destroy_compile_request)(req) };
        }))
    }

    /// Adds the code generation target (with the DXIL profile and precise FP mode when needed).
    pub(super) fn add_codegen_target(
        &self,
        request: *mut SlangCompileRequest,
        target: ShaderTarget,
    ) -> Result<i32> {
        let target_index =
            unsafe { (self.library.add_code_gen_target)(request, target.to_slang_target() as i32) };
        if target_index < 0 {
            return Err(crate::error::NgpuError::from_backend(anyhow::anyhow!(
                "Failed to add code generation target"
            )));
        }
        if target != ShaderTarget::Dxil {
            return Ok(target_index);
        }

        let profile_name = CString::new("sm_6_6")?;
        let profile_id =
            unsafe { global_session_find_profile(self.global_session, profile_name.as_ptr()) };
        if profile_id > 0 {
            unsafe {
                (self.library.set_target_profile)(request, target_index, profile_id);
            }
            tracing::debug!("Set DXIL target profile to sm_6_6 (id={})", profile_id);
        } else {
            tracing::warn!("Could not find sm_6_6 profile, using default");
        }
        unsafe {
            (self.library.set_target_floating_point_mode)(
                request,
                target_index,
                SLANG_FLOATING_POINT_MODE_PRECISE,
            );
        }
        Ok(target_index)
    }

    pub(super) fn add_source_and_entry_points(
        &self,
        request: *mut SlangCompileRequest,
        source: &str,
        entry_points: &[(&str, SlangStage)],
    ) -> Result<()> {
        let unit_name = CString::new("shader")?;
        let translation_unit = unsafe {
            (self.library.add_translation_unit)(
                request,
                SlangSourceLanguage::Slang as i32,
                unit_name.as_ptr(),
            )
        };
        if translation_unit < 0 {
            return Err(crate::error::NgpuError::from_backend(anyhow::anyhow!(
                "Failed to add translation unit"
            )));
        }

        let source_path = CString::new("shader.slang")?;
        let source_cstr = CString::new(source)
            .context("Source contains null bytes")
            .map_err(crate::error::NgpuError::from_backend)?;
        unsafe {
            (self.library.add_translation_unit_source_string)(
                request,
                translation_unit,
                source_path.as_ptr(),
                source_cstr.as_ptr(),
            );
        }

        for (name, stage) in entry_points {
            let name_cstr = CString::new(*name)
                .context("Entry point name contains null bytes")
                .map_err(crate::error::NgpuError::from_backend)?;
            let entry_index = unsafe {
                (self.library.add_entry_point)(
                    request,
                    translation_unit,
                    name_cstr.as_ptr(),
                    *stage as i32,
                )
            };
            if entry_index < 0 {
                return Err(crate::error::NgpuError::from_backend(anyhow::anyhow!(
                    "Failed to add entry point: {name}"
                )));
            }
        }
        Ok(())
    }

    pub(super) fn apply_optimization_level(
        &self,
        request: *mut SlangCompileRequest,
        optimization_level: OptimizationLevel,
    ) {
        let ffi_level = match optimization_level {
            OptimizationLevel::Default => return,
            OptimizationLevel::None => SLANG_OPTIMIZATION_LEVEL_NONE,
            OptimizationLevel::High => SLANG_OPTIMIZATION_LEVEL_HIGH,
            OptimizationLevel::Maximal => SLANG_OPTIMIZATION_LEVEL_MAXIMAL,
        };
        unsafe { (self.library.set_optimization_level)(request, ffi_level) };
        tracing::info!("Slang optimization level set to {:?}", optimization_level);
    }

    pub(super) fn run_compile(&self, request: *mut SlangCompileRequest) -> Result<()> {
        let result = unsafe { (self.library.compile)(request) };
        if slang_succeeded(result) {
            return Ok(());
        }
        let diag_ptr = unsafe { (self.library.get_diagnostic_output)(request) };
        let diagnostic = if diag_ptr.is_null() {
            "Unknown compilation error".to_string()
        } else {
            unsafe { CStr::from_ptr(diag_ptr) }
                .to_string_lossy()
                .into_owned()
        };
        Err(crate::error::NgpuError::from_backend(anyhow::anyhow!(
            "Slang compilation failed:\n{diagnostic}"
        )))
    }
}

impl Drop for SlangCompiler {
    fn drop(&mut self) {
        let _guard = SLANG_PROCESS_LOCK.lock_unpoisoned();
        if !self.global_session.is_null() {
            unsafe { global_session_release(self.global_session) };
            self.global_session = std::ptr::null_mut();
        }
    }
}
