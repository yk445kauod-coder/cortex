//! Exercises the exported C ABI the way a C or Python host does: only through
//! the `cortex_engine_*` symbols, raw pointers and integer status codes.

use std::ffi::{CStr, CString};
use std::ptr;

use cortex_ffi::{
    CORTEX_ERROR_EVAL, CORTEX_ERROR_INVALID_ARGUMENT, CORTEX_FFI_ABI_VERSION, CORTEX_OK,
    CortexEngine, cortex_engine_abi_version, cortex_engine_error_code, cortex_engine_error_message,
    cortex_engine_eval, cortex_engine_free, cortex_engine_new, cortex_engine_output_len,
    cortex_engine_output_ptr, cortex_engine_reset, cortex_engine_version,
};

fn c(value: &str) -> CString {
    CString::new(value).expect("test source has no interior NUL")
}

fn eval(engine: *mut CortexEngine, source: &str) -> i32 {
    let name = c("<abi>");
    let source = c(source);
    unsafe { cortex_engine_eval(engine, name.as_ptr(), source.as_ptr()) }
}

fn output(engine: *mut CortexEngine) -> String {
    let pointer = unsafe { cortex_engine_output_ptr(engine) };
    let len = unsafe { cortex_engine_output_len(engine) };
    if len == 0 {
        return String::new();
    }
    assert!(!pointer.is_null(), "non-empty output needs a pointer");
    let bytes = unsafe { std::slice::from_raw_parts(pointer, len) };
    String::from_utf8(bytes.to_vec()).expect("engine output is UTF-8")
}

fn error_code(engine: *mut CortexEngine) -> String {
    let pointer = unsafe { cortex_engine_error_code(engine) };
    assert!(!pointer.is_null(), "error code pointer is never null");
    unsafe { CStr::from_ptr(pointer) }
        .to_string_lossy()
        .into_owned()
}

fn error_message(engine: *mut CortexEngine) -> String {
    let pointer = unsafe { cortex_engine_error_message(engine) };
    assert!(!pointer.is_null(), "error message pointer is never null");
    unsafe { CStr::from_ptr(pointer) }
        .to_string_lossy()
        .into_owned()
}

#[test]
fn show_writes_captured_output() {
    let engine = cortex_engine_new();
    assert!(!engine.is_null(), "engine allocation failed");
    assert_eq!(eval(engine, "show 2 + 2"), CORTEX_OK);
    assert_eq!(output(engine), "4\n");
    assert_eq!(error_code(engine), "");
    assert_eq!(error_message(engine), "");
    unsafe { cortex_engine_free(engine) };
}

#[test]
fn bare_expression_reports_its_value() {
    let engine = cortex_engine_new();
    assert_eq!(eval(engine, "2 + 2"), CORTEX_OK);
    assert_eq!(output(engine), "4\n");
    unsafe { cortex_engine_free(engine) };
}

#[test]
fn definitions_persist_across_evals() {
    let engine = cortex_engine_new();
    assert_eq!(eval(engine, "set total to 40"), CORTEX_OK);
    assert_eq!(output(engine), "");
    assert_eq!(eval(engine, "show total + 2"), CORTEX_OK);
    assert_eq!(output(engine), "42\n");
    unsafe { cortex_engine_free(engine) };
}

#[test]
fn failure_returns_code_one_with_a_diagnostic() {
    let engine = cortex_engine_new();
    assert_eq!(eval(engine, "show missing_value + 1"), CORTEX_ERROR_EVAL);
    let code = error_code(engine);
    let message = error_message(engine);
    assert!(!code.is_empty(), "failure needs a machine-readable code");
    assert!(
        code.starts_with("CTX"),
        "expected a Cortex diagnostic code, got {code:?}"
    );
    assert!(!message.is_empty(), "failure needs a message");
    assert!(message.contains(&code), "message should name the code");

    // A failed eval leaves the engine usable for the next snippet.
    assert_eq!(eval(engine, "show 1 + 1"), CORTEX_OK);
    assert_eq!(output(engine), "2\n");
    assert_eq!(error_code(engine), "");
    unsafe { cortex_engine_free(engine) };
}

#[test]
fn null_and_invalid_arguments_are_rejected_without_dereferencing() {
    let name = c("<abi>");
    let source = c("show 1");

    assert_eq!(
        unsafe { cortex_engine_eval(ptr::null_mut(), name.as_ptr(), source.as_ptr()) },
        CORTEX_ERROR_INVALID_ARGUMENT
    );

    let engine = cortex_engine_new();
    assert_eq!(
        unsafe { cortex_engine_eval(engine, ptr::null(), source.as_ptr()) },
        CORTEX_ERROR_INVALID_ARGUMENT
    );
    assert!(!error_code(engine).is_empty());
    assert!(!error_message(engine).is_empty());

    assert_eq!(
        unsafe { cortex_engine_eval(engine, name.as_ptr(), ptr::null()) },
        CORTEX_ERROR_INVALID_ARGUMENT
    );

    let invalid = CString::new(vec![b's', b'h', b'o', b'w', b' ', 0xff]).expect("no interior NUL");
    assert_eq!(
        unsafe { cortex_engine_eval(engine, name.as_ptr(), invalid.as_ptr()) },
        CORTEX_ERROR_INVALID_ARGUMENT
    );
    assert!(!error_message(engine).is_empty());

    // Null handles answer every accessor without touching memory.
    assert!(unsafe { cortex_engine_output_ptr(ptr::null_mut()) }.is_null());
    assert_eq!(unsafe { cortex_engine_output_len(ptr::null_mut()) }, 0);
    assert!(unsafe { cortex_engine_error_code(ptr::null_mut()) }.is_null());
    assert!(unsafe { cortex_engine_error_message(ptr::null_mut()) }.is_null());
    unsafe {
        cortex_engine_reset(ptr::null_mut());
        cortex_engine_free(ptr::null_mut());
    }

    unsafe { cortex_engine_free(engine) };
}

#[test]
fn reset_clears_definitions() {
    let engine = cortex_engine_new();
    assert_eq!(eval(engine, "set kept to 7"), CORTEX_OK);
    assert_eq!(eval(engine, "show kept"), CORTEX_OK);
    assert_eq!(output(engine), "7\n");

    unsafe { cortex_engine_reset(engine) };
    assert_eq!(output(engine), "");
    assert_eq!(error_code(engine), "");
    assert_eq!(eval(engine, "show kept"), CORTEX_ERROR_EVAL);

    assert_eq!(eval(engine, "set kept to 1"), CORTEX_OK);
    assert_eq!(eval(engine, "show kept"), CORTEX_OK);
    assert_eq!(output(engine), "1\n");
    unsafe { cortex_engine_free(engine) };
}

#[test]
fn free_does_not_crash() {
    for _ in 0..4 {
        let engine = cortex_engine_new();
        assert!(!engine.is_null());
        assert_eq!(eval(engine, "show \"hello\""), CORTEX_OK);
        unsafe { cortex_engine_free(engine) };
    }
}

#[test]
fn abi_version_matches_the_header_generation() {
    assert_eq!(cortex_engine_abi_version(), 1);
    assert_eq!(cortex_engine_abi_version(), CORTEX_FFI_ABI_VERSION);
}

#[test]
fn version_is_a_non_empty_static_string() {
    let pointer = cortex_engine_version();
    assert!(!pointer.is_null());
    let version = unsafe { CStr::from_ptr(pointer) }.to_str().expect("utf-8");
    assert!(
        version
            .split('.')
            .next()
            .is_some_and(|major| major.chars().all(|ch| ch.is_ascii_digit())),
        "unexpected version string {version:?}"
    );
}
