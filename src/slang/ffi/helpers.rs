use super::{
    IGlobalSession, IGlobalSessionVtable, ISession, ISessionVtable, ISlangBlob, SessionDesc,
    SlangCompileRequest, SlangProfileID, SlangResult,
};
#[cfg(test)]
use super::{PreprocessorMacroDesc, SlangGlobalSessionDesc};
use std::ffi::c_void;
use std::os::raw::c_char;

// ============================================================================
// User-defined attribute reflection
// ============================================================================

// ISlangBlob interface methods (COM-style vtable)
pub type FnBlobGetBufferPointer = unsafe extern "C" fn(blob: *mut ISlangBlob) -> *const c_void;
pub type FnBlobGetBufferSize = unsafe extern "C" fn(blob: *mut ISlangBlob) -> usize;
pub type FnBlobRelease = unsafe extern "C" fn(blob: *mut ISlangBlob) -> u32;

/// `ISlangBlob` vtable layout (COM-style)
#[repr(C)]
pub struct ISlangBlobVtable {
    // ISlangUnknown methods
    pub query_interface: *const c_void,
    pub add_ref: *const c_void,
    pub release: unsafe extern "C" fn(this: *mut ISlangBlob) -> u32,
    // ISlangBlob methods
    pub get_buffer_pointer: unsafe extern "C" fn(this: *mut ISlangBlob) -> *const c_void,
    pub get_buffer_size: unsafe extern "C" fn(this: *mut ISlangBlob) -> usize,
}

/// Helper to get blob data
///
/// # Safety
/// The blob pointer must be valid and point to a valid `ISlangBlob` COM object.
pub unsafe fn blob_get_data(blob: *mut ISlangBlob) -> (*const u8, usize) {
    unsafe {
        // ISlangBlob is a COM object, first pointer is vtable
        let vtable_ptr = *(blob as *const *const ISlangBlobVtable);
        let vtable = &*vtable_ptr;

        let ptr = (vtable.get_buffer_pointer)(blob).cast::<u8>();
        let size = (vtable.get_buffer_size)(blob);

        (ptr, size)
    }
}

/// Helper to release blob
///
/// # Safety
/// The blob pointer must be valid and point to a valid `ISlangBlob` COM object.
pub unsafe fn blob_release(blob: *mut ISlangBlob) {
    unsafe {
        let vtable_ptr = *(blob as *const *const ISlangBlobVtable);
        let vtable = &*vtable_ptr;
        (vtable.release)(blob);
    }
}

// ============================================================================
// COM Interface Helpers
// ============================================================================

/// Create a session from a global session with preprocessor macros
///
/// # Safety
/// The `global_session` pointer must be valid.
pub unsafe fn global_session_create_session(
    global_session: *mut IGlobalSession,
    desc: *const SessionDesc,
    out_session: *mut *mut ISession,
) -> SlangResult {
    unsafe {
        let vtable_ptr = *(global_session as *const *const IGlobalSessionVtable);
        let vtable = &*vtable_ptr;
        (vtable.create_session)(global_session, desc, out_session)
    }
}

/// Find a profile by name using the global session
///
/// # Safety
/// The `global_session` pointer must be valid.
pub unsafe fn global_session_find_profile(
    global_session: *mut IGlobalSession,
    name: *const c_char,
) -> SlangProfileID {
    unsafe {
        let vtable_ptr = *(global_session as *const *const IGlobalSessionVtable);
        let vtable = &*vtable_ptr;
        (vtable.find_profile)(global_session, name)
    }
}

/// Release a global session
///
/// # Safety
/// The `global_session` pointer must be valid.
pub unsafe fn global_session_release(global_session: *mut IGlobalSession) -> u32 {
    unsafe {
        let vtable_ptr = *(global_session as *const *const IGlobalSessionVtable);
        let vtable = &*vtable_ptr;
        (vtable.release)(global_session)
    }
}

/// Release a session
///
/// # Safety
/// The session pointer must be valid.
pub unsafe fn session_release(session: *mut ISession) -> u32 {
    unsafe {
        let vtable_ptr = *(session as *const *const ISessionVtable);
        let vtable = &*vtable_ptr;
        (vtable.release)(session)
    }
}

/// Create a compile request from an `ISession`
///
/// # Safety
/// The session pointer must be valid.
pub unsafe fn session_create_compile_request(
    session: *mut ISession,
    out_compile_request: *mut *mut SlangCompileRequest,
) -> SlangResult {
    unsafe {
        let vtable_ptr = *(session as *const *const ISessionVtable);
        let vtable = &*vtable_ptr;
        (vtable.create_compile_request)(session, out_compile_request)
    }
}

// ============================================================================
// Size assertions to catch FFI layout mismatches
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_struct_sizes() {
        // SlangGlobalSessionDesc: 4 + 4 + 4 + 1 + 3(pad) + 64 = 80 bytes
        assert_eq!(
            std::mem::size_of::<SlangGlobalSessionDesc>(),
            80,
            "SlangGlobalSessionDesc size mismatch"
        );

        // SessionDesc: Expected ~96 bytes on 64-bit
        // 8 + 8 + 8 + 4 + 4 + 8 + 8 + 8 + 8 + 8 + 1 + 1 + 6 + 8 + 4 + 1 + 3 = 96
        assert_eq!(
            std::mem::size_of::<SessionDesc>(),
            96,
            "SessionDesc size mismatch"
        );

        // PreprocessorMacroDesc: 2 pointers = 16 bytes
        assert_eq!(
            std::mem::size_of::<PreprocessorMacroDesc>(),
            16,
            "PreprocessorMacroDesc size mismatch"
        );
    }
}
