//! C ABI for embedding the Cortex runtime in C, C++, Python, Node and any other
//! host that can call a C shared library.
//!
//! This crate is the only audited `unsafe` boundary in the workspace: every
//! other crate keeps `#![forbid(unsafe_code)]`. The exported surface is small on
//! purpose: one opaque engine handle, an eval entry point, output and error
//! accessors, a reset, a version string and an ABI-version accessor. A host
//! creates an engine, evaluates snippets against it (definitions persist between
//! calls), reads the captured output, and frees the engine.
//!
//! # Ownership
//!
//! Pointers returned by [`cortex_engine_output_ptr`], [`cortex_engine_error_code`],
//! [`cortex_engine_error_message`] and [`cortex_engine_version`] are owned by the
//! engine (or by the library, for the version string). They stay valid until the
//! next eval, reset or free on that engine, so callers must copy them
//! immediately.
//!
//! # Threading
//!
//! An engine owns a single-threaded VM and is not safe to use from several
//! threads at once. Use one engine per thread, or serialise access with a lock
//! in the host. Different engines are independent.
//!
//! # Panics
//!
//! Every entry point catches panics and reports [`CORTEX_ERROR_PANIC`]; no Rust
//! unwind ever crosses the boundary. A caught panic still runs the process-wide
//! panic hook, which prints to stderr unless the host replaced the hook.

use std::ffi::{CStr, CString, c_char, c_int};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use cortex_runtime::{ReplSession, RunOptions};

/// The call succeeded; the captured output (possibly empty) is available.
pub const CORTEX_OK: c_int = 0;
/// The snippet failed to compile or run; see the engine's error code and message.
pub const CORTEX_ERROR_EVAL: c_int = 1;
/// A null handle, null string, or a string that is not valid UTF-8.
pub const CORTEX_ERROR_INVALID_ARGUMENT: c_int = 2;
/// The runtime panicked; the panic was caught at the ABI boundary.
pub const CORTEX_ERROR_PANIC: c_int = 3;

/// The ABI generation, matching `CORTEX_FFI_ABI_VERSION` in `cortex_ffi.h`.
///
/// It changes only for a breaking change to the exported surface. Hosts compare
/// the value they compiled against with [`cortex_engine_abi_version`] after
/// loading the library.
pub const CORTEX_FFI_ABI_VERSION: u32 = 1;

const CODE_INVALID_ARGUMENT: &str = "CORTEX_FFI_INVALID_ARGUMENT";
const CODE_PANIC: &str = "CORTEX_FFI_PANIC";
const CODE_EVAL_FAILED: &str = "CORTEX_FFI_EVAL_FAILED";

static VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), "\0");

/// A persistent Cortex session: one VM, one module and one heap across evals.
///
/// The type is opaque to C hosts, which only ever hold a `cortex_engine_t *`.
pub struct CortexEngine {
    session: ReplSession,
    output: Vec<u8>,
    error_code: CString,
    error_message: CString,
}

impl CortexEngine {
    fn new() -> Self {
        Self {
            session: ReplSession::with_options("<embed>", RunOptions::default()),
            output: Vec::new(),
            error_code: CString::default(),
            error_message: CString::default(),
        }
    }

    fn clear_diagnostics(&mut self) {
        self.error_code = CString::default();
        self.error_message = CString::default();
    }

    fn set_error(&mut self, code: &str, message: &str) {
        self.error_code = c_string(code);
        self.error_message = c_string(message);
    }

    fn eval(&mut self, name: &str, source: &str) -> c_int {
        self.output.clear();
        self.clear_diagnostics();
        match guard(AssertUnwindSafe(|| self.session.eval(source, name))) {
            Some(Ok(result)) => {
                self.output = result.output.into_bytes();
                if let Some(value) = result.value {
                    self.output.extend_from_slice(value.as_bytes());
                    self.output.push(b'\n');
                }
                CORTEX_OK
            }
            Some(Err(failure)) => {
                self.output = failure.output.into_bytes();
                let code = failure
                    .diagnostics
                    .first()
                    .map_or(CODE_EVAL_FAILED, |diagnostic| diagnostic.code);
                let mut message = failure
                    .diagnostics
                    .iter()
                    .map(|diagnostic| match diagnostic.line {
                        Some(line) => {
                            format!(
                                "{}: {} (line {line})",
                                diagnostic.code, diagnostic.message_en
                            )
                        }
                        None => format!("{}: {}", diagnostic.code, diagnostic.message_en),
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                if message.is_empty() {
                    message = format!("{CODE_EVAL_FAILED}: the snippet did not run");
                }
                self.set_error(code, &message);
                CORTEX_ERROR_EVAL
            }
            None => {
                self.set_error(
                    CODE_PANIC,
                    "the Cortex runtime panicked while evaluating the snippet",
                );
                CORTEX_ERROR_PANIC
            }
        }
    }
}

/// Builds a NUL-terminated copy of `text`; interior NULs become spaces so a
/// diagnostic that quotes hostile source can never fail conversion.
fn c_string(text: &str) -> CString {
    CString::new(text.replace('\0', " ")).unwrap_or_default()
}

/// Runs `body`, turning a panic into `None` so it never unwinds across the ABI.
fn guard<T>(body: impl FnOnce() -> T) -> Option<T> {
    catch_unwind(AssertUnwindSafe(body)).ok()
}

/// Reads a NUL-terminated UTF-8 argument.
///
/// # Safety
///
/// A non-null `value` must point to a NUL-terminated string that stays valid for
/// the duration of the call.
unsafe fn read_c_str<'a>(value: *const c_char) -> Result<&'a str, &'static str> {
    if value.is_null() {
        return Err("argument is null");
    }
    unsafe { CStr::from_ptr(value) }
        .to_str()
        .map_err(|_| "argument is not valid UTF-8")
}

/// Creates an engine. Returns null if allocation fails.
#[unsafe(no_mangle)]
pub extern "C" fn cortex_engine_new() -> *mut CortexEngine {
    guard(|| Box::into_raw(Box::new(CortexEngine::new()))).unwrap_or(ptr::null_mut())
}

/// Frees an engine. Passing null is allowed and does nothing.
///
/// # Safety
///
/// `engine` must be a pointer returned by [`cortex_engine_new`] that has not been
/// freed, and must not be used again afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cortex_engine_free(engine: *mut CortexEngine) {
    if engine.is_null() {
        return;
    }
    let _ = guard(|| drop(unsafe { Box::from_raw(engine) }));
}

/// Evaluates one snippet on the engine, keeping earlier definitions.
///
/// Returns [`CORTEX_OK`] with the output available through
/// [`cortex_engine_output_ptr`], or an error code with details available through
/// [`cortex_engine_error_code`] and [`cortex_engine_error_message`]. `name` labels
/// the snippet in diagnostics; `source` is Cortex source text.
///
/// # Safety
///
/// `engine` must be a live pointer from [`cortex_engine_new`]; `name` and `source`
/// must be NUL-terminated strings valid for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cortex_engine_eval(
    engine: *mut CortexEngine,
    name: *const c_char,
    source: *const c_char,
) -> c_int {
    let Some(engine) = (unsafe { engine.as_mut() }) else {
        return CORTEX_ERROR_INVALID_ARGUMENT;
    };
    engine.output.clear();
    engine.clear_diagnostics();

    let name = match unsafe { read_c_str(name) } {
        Ok(name) => name,
        Err(reason) => {
            engine.set_error(CODE_INVALID_ARGUMENT, &format!("name: {reason}"));
            return CORTEX_ERROR_INVALID_ARGUMENT;
        }
    };
    let source = match unsafe { read_c_str(source) } {
        Ok(source) => source,
        Err(reason) => {
            engine.set_error(CODE_INVALID_ARGUMENT, &format!("source: {reason}"));
            return CORTEX_ERROR_INVALID_ARGUMENT;
        }
    };

    engine.eval(name, source)
}

/// Discards definitions, heap values and any output or error. Passing null does
/// nothing.
///
/// # Safety
///
/// `engine` must be a live pointer from [`cortex_engine_new`] or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cortex_engine_reset(engine: *mut CortexEngine) {
    let Some(engine) = (unsafe { engine.as_mut() }) else {
        return;
    };
    let _ = guard(AssertUnwindSafe(|| {
        engine.session.clear();
        engine.output.clear();
        engine.clear_diagnostics();
    }));
}

/// Returns the captured output of the last eval, or null when there is none.
///
/// # Safety
///
/// `engine` must be a live pointer from [`cortex_engine_new`] or null. The
/// returned pointer is valid until the next eval, reset or free on `engine`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cortex_engine_output_ptr(engine: *const CortexEngine) -> *const u8 {
    match unsafe { engine.as_ref() } {
        Some(engine) if !engine.output.is_empty() => engine.output.as_ptr(),
        _ => ptr::null(),
    }
}

/// Returns the length in bytes of the last eval's captured output.
///
/// # Safety
///
/// `engine` must be a live pointer from [`cortex_engine_new`] or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cortex_engine_output_len(engine: *const CortexEngine) -> usize {
    match unsafe { engine.as_ref() } {
        Some(engine) => engine.output.len(),
        None => 0,
    }
}

/// Returns the machine-readable error code of the last eval, or `""` on success.
///
/// The code is a Cortex diagnostic code such as `CTX201` for compile and runtime
/// failures, or a stable `CORTEX_FFI_*` token for argument and panic failures.
///
/// # Safety
///
/// `engine` must be a live pointer from [`cortex_engine_new`]; the returned
/// pointer is valid until the next eval, reset or free on `engine`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cortex_engine_error_code(engine: *const CortexEngine) -> *const c_char {
    match unsafe { engine.as_ref() } {
        Some(engine) => engine.error_code.as_ptr(),
        None => ptr::null(),
    }
}

/// Returns the human-readable error message of the last eval, or `""` on success.
///
/// # Safety
///
/// `engine` must be a live pointer from [`cortex_engine_new`]; the returned
/// pointer is valid until the next eval, reset or free on `engine`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cortex_engine_error_message(engine: *const CortexEngine) -> *const c_char {
    match unsafe { engine.as_ref() } {
        Some(engine) => engine.error_message.as_ptr(),
        None => ptr::null(),
    }
}

/// Returns the crate version as a static NUL-terminated string.
#[unsafe(no_mangle)]
pub extern "C" fn cortex_engine_version() -> *const c_char {
    VERSION.as_ptr().cast()
}

/// Returns the ABI generation of the loaded library.
///
/// Hosts compare this with the `CORTEX_FFI_ABI_VERSION` they compiled against
/// and refuse to call the rest of the ABI when the two differ.
#[unsafe(no_mangle)]
pub extern "C" fn cortex_engine_abi_version() -> u32 {
    CORTEX_FFI_ABI_VERSION
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_turns_a_panic_into_none() {
        assert_eq!(guard(|| 7), Some(7));
        assert_eq!(guard(|| panic!("boundary check")), None);
    }

    #[test]
    fn c_string_replaces_interior_nuls() {
        assert_eq!(c_string("a\0b").to_str().unwrap(), "a b");
    }
}
