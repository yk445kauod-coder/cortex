//! Exercises the exported C ABI the way a C or Python host does: only through
//! the `cortex_engine_*` symbols, raw pointers and integer status codes.

use std::ffi::{CStr, CString};
use std::ptr;

use cortex_ffi::{
    CORTEX_ERROR_EVAL, CORTEX_ERROR_INVALID_ARGUMENT, CORTEX_FFI_ABI_VERSION,
    CORTEX_MAX_BYTECODE_BYTES, CORTEX_MAX_CALL_ARGS, CORTEX_OK, CortexEngine, CortexValue,
    cortex_engine_abi_version, cortex_engine_call, cortex_engine_error_code,
    cortex_engine_error_message, cortex_engine_eval, cortex_engine_eval_bytecode,
    cortex_engine_free, cortex_engine_new, cortex_engine_output_len, cortex_engine_output_ptr,
    cortex_engine_reset, cortex_engine_version, cortex_value_free, cortex_value_new_bool,
    cortex_value_new_float, cortex_value_new_int, cortex_value_new_null, cortex_value_new_string,
};

fn c(value: &str) -> CString {
    CString::new(value).expect("test source has no interior NUL")
}

fn eval(engine: *mut CortexEngine, source: &str) -> i32 {
    let name = c("<abi>");
    let source = c(source);
    unsafe { cortex_engine_eval(engine, name.as_ptr(), source.as_ptr()) }
}

fn call(engine: *mut CortexEngine, name: &str, args: &[*const CortexValue]) -> i32 {
    let name = c(name);
    unsafe { cortex_engine_call(engine, name.as_ptr(), args.as_ptr(), args.len()) }
}

fn bytecode(source: &str) -> Vec<u8> {
    let module = cortex_runtime::compile_source(source, "<abi>").expect("test source compiles");
    cortex_bytecode::serialize(&module)
}

fn eval_bytecode(engine: *mut CortexEngine, bytes: &[u8]) -> i32 {
    unsafe { cortex_engine_eval_bytecode(engine, bytes.as_ptr(), bytes.len()) }
}

/// Owns value handles so a test never leaks one, however it exits.
struct Values(Vec<*mut CortexValue>);

impl Values {
    fn new() -> Self {
        Self(Vec::new())
    }

    fn push(&mut self, value: *mut CortexValue) -> *const CortexValue {
        assert!(!value.is_null(), "value allocation failed");
        self.0.push(value);
        value.cast_const()
    }

    fn handles(&self) -> Vec<*const CortexValue> {
        self.0.iter().map(|value| value.cast_const()).collect()
    }
}

impl Drop for Values {
    fn drop(&mut self) {
        for value in self.0.drain(..) {
            unsafe { cortex_value_free(value) };
        }
    }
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
fn bytecode_runs_compiled_modules_and_replaces_definitions() {
    let engine = cortex_engine_new();
    assert!(!engine.is_null(), "engine allocation failed");
    assert_eq!(eval(engine, "set kept to 7"), CORTEX_OK);

    let bytes = bytecode("func add(a, b) {\n  return a + b\n}\nshow add(20, 22)\n");
    assert_eq!(eval_bytecode(engine, &bytes), CORTEX_OK);
    assert_eq!(output(engine), "42\n");
    assert_eq!(error_code(engine), "");

    // The module replaced the engine's definitions instead of extending them.
    assert_eq!(eval(engine, "show kept"), CORTEX_ERROR_EVAL);

    // Its top-level functions are callable through the value ABI.
    let mut values = Values::new();
    values.push(cortex_value_new_int(2));
    values.push(cortex_value_new_int(3));
    assert_eq!(call(engine, "add", &values.handles()), CORTEX_OK);
    assert_eq!(output(engine), "5\n");

    unsafe { cortex_engine_free(engine) };
}

#[test]
fn bytecode_rejects_broken_buffers_and_keeps_the_engine_usable() {
    let engine = cortex_engine_new();
    let bytes = bytecode("show 2 + 2\n");

    // Truncated bytes fail the container check with a Cortex diagnostic.
    let truncated = &bytes[..bytes.len() - 8];
    assert_eq!(eval_bytecode(engine, truncated), CORTEX_ERROR_EVAL);
    assert_eq!(error_code(engine), "CTX204");
    assert!(error_message(engine).contains("CTX204"));

    // A zero length reaches the deserializer without dereferencing the pointer.
    assert_eq!(
        unsafe { cortex_engine_eval_bytecode(engine, ptr::null(), 0) },
        CORTEX_ERROR_EVAL
    );
    assert_eq!(error_code(engine), "CTX204");

    // A null buffer with a length is an argument error, never a read.
    assert_eq!(
        unsafe { cortex_engine_eval_bytecode(engine, ptr::null(), 4) },
        CORTEX_ERROR_INVALID_ARGUMENT
    );
    assert_eq!(error_code(engine), "CORTEX_FFI_INVALID_ARGUMENT");

    // Oversized buffers are rejected before deserializing.
    assert_eq!(
        unsafe {
            cortex_engine_eval_bytecode(engine, bytes.as_ptr(), CORTEX_MAX_BYTECODE_BYTES + 1)
        },
        CORTEX_ERROR_INVALID_ARGUMENT
    );
    assert_eq!(error_code(engine), "CORTEX_FFI_INVALID_ARGUMENT");

    assert_eq!(
        unsafe { cortex_engine_eval_bytecode(ptr::null_mut(), bytes.as_ptr(), bytes.len()) },
        CORTEX_ERROR_INVALID_ARGUMENT
    );

    // The engine still runs the same module after every rejection.
    assert_eq!(eval_bytecode(engine, &bytes), CORTEX_OK);
    assert_eq!(output(engine), "4\n");
    assert_eq!(error_code(engine), "");
    unsafe { cortex_engine_free(engine) };
}

#[test]
fn the_committed_bytecode_fixture_still_runs() {
    // Shared with the Python suite; regenerate it when the container version
    // changes (see docs/FFI.md).
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../python/tests/fixtures/hello.cortexc");
    let bytes = std::fs::read(&path).expect("the committed bytecode fixture is readable");
    assert!(bytes.len() < 1024, "keep the fixture tiny");

    let engine = cortex_engine_new();
    assert_eq!(eval_bytecode(engine, &bytes), CORTEX_OK);
    assert_eq!(output(engine), "4\n");
    assert_eq!(error_code(engine), "");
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

#[test]
fn call_passes_integer_arguments_to_a_function() {
    let engine = cortex_engine_new();
    assert!(!engine.is_null(), "engine allocation failed");
    assert_eq!(
        eval(engine, "func add(a, b) {\n  return a + b\n}"),
        CORTEX_OK
    );

    let mut values = Values::new();
    values.push(cortex_value_new_int(2));
    values.push(cortex_value_new_int(3));
    assert_eq!(call(engine, "add", &values.handles()), CORTEX_OK);
    assert_eq!(output(engine), "5\n");
    assert_eq!(error_code(engine), "");
    assert_eq!(error_message(engine), "");

    // Handles stay usable for a second call and definitions persist.
    assert_eq!(call(engine, "add", &values.handles()), CORTEX_OK);
    assert_eq!(output(engine), "5\n");
    drop(values);

    assert_eq!(eval(engine, "show 1 + 1"), CORTEX_OK);
    assert_eq!(output(engine), "2\n");
    unsafe { cortex_engine_free(engine) };
}

#[test]
fn call_passes_strings_and_the_other_primitives() {
    let engine = cortex_engine_new();
    assert_eq!(
        eval(
            engine,
            "func echo(text) {\n  return text\n}\nfunc describe(value) {\n  return str(value)\n}"
        ),
        CORTEX_OK
    );

    let mut values = Values::new();
    let text = c("hello, Cortex");
    values.push(unsafe { cortex_value_new_string(text.as_ptr()) });
    assert_eq!(call(engine, "echo", &values.handles()), CORTEX_OK);
    assert_eq!(output(engine), "hello, Cortex\n");
    drop(values);

    for (value, expected) in [
        (cortex_value_new_null(), "null\n"),
        (cortex_value_new_bool(1), "true\n"),
        (cortex_value_new_bool(0), "false\n"),
        (cortex_value_new_float(1.5), "1.5\n"),
        (cortex_value_new_int(-7), "-7\n"),
    ] {
        let mut values = Values::new();
        values.push(value);
        assert_eq!(call(engine, "describe", &values.handles()), CORTEX_OK);
        assert_eq!(output(engine), expected);
    }

    unsafe { cortex_engine_free(engine) };
}

#[test]
fn call_rejects_null_and_oversized_arguments() {
    let engine = cortex_engine_new();
    assert_eq!(eval(engine, "func count(a) {\n  return 1\n}"), CORTEX_OK);
    let name = c("count");

    // A null value inside the array.
    let mut values = Values::new();
    values.push(cortex_value_new_int(1));
    let with_null = [values.handles()[0], ptr::null()];
    assert_eq!(
        unsafe { cortex_engine_call(engine, name.as_ptr(), with_null.as_ptr(), 2) },
        CORTEX_ERROR_INVALID_ARGUMENT
    );
    assert_eq!(error_code(engine), "CORTEX_FFI_INVALID_ARGUMENT");
    assert!(
        error_message(engine).contains("args[1]"),
        "the message should name the bad element: {}",
        error_message(engine)
    );

    // A null array with a non-zero count.
    assert_eq!(
        unsafe { cortex_engine_call(engine, name.as_ptr(), ptr::null(), 1) },
        CORTEX_ERROR_INVALID_ARGUMENT
    );
    assert_eq!(error_code(engine), "CORTEX_FFI_INVALID_ARGUMENT");

    // Too many arguments: rejected before the array is read.
    assert_eq!(
        unsafe {
            cortex_engine_call(
                engine,
                name.as_ptr(),
                values.handles().as_ptr(),
                CORTEX_MAX_CALL_ARGS + 1,
            )
        },
        CORTEX_ERROR_INVALID_ARGUMENT
    );
    assert!(
        error_message(engine).contains(&CORTEX_MAX_CALL_ARGS.to_string()),
        "the message should name the limit: {}",
        error_message(engine)
    );

    // A null name and a null engine.
    assert_eq!(
        unsafe { cortex_engine_call(engine, ptr::null(), ptr::null(), 0) },
        CORTEX_ERROR_INVALID_ARGUMENT
    );
    assert_eq!(
        unsafe { cortex_engine_call(ptr::null_mut(), name.as_ptr(), ptr::null(), 0) },
        CORTEX_ERROR_INVALID_ARGUMENT
    );

    // Zero arguments with a null array is fine; the arity check reports a
    // diagnostic rather than an argument error.
    assert_eq!(
        unsafe { cortex_engine_call(engine, name.as_ptr(), ptr::null(), 0) },
        CORTEX_ERROR_EVAL
    );
    assert_eq!(error_code(engine), "CTX302");
    assert!(
        error_message(engine).contains("missing argument"),
        "unexpected arity message: {}",
        error_message(engine)
    );

    unsafe { cortex_engine_free(engine) };
}

#[test]
fn call_reports_an_unknown_function() {
    let engine = cortex_engine_new();
    let mut values = Values::new();
    values.push(cortex_value_new_int(1));
    assert_eq!(
        call(engine, "missing_function", &values.handles()),
        CORTEX_ERROR_EVAL
    );
    assert_eq!(error_code(engine), "CTX003");
    assert!(error_message(engine).contains("CTX003"));
    assert!(error_message(engine).contains("missing_function"));

    // The engine keeps working afterwards.
    assert_eq!(eval(engine, "show 2"), CORTEX_OK);
    assert_eq!(output(engine), "2\n");
    unsafe { cortex_engine_free(engine) };
}

#[test]
fn value_handles_reject_invalid_strings_and_free_cleanly() {
    assert!(unsafe { cortex_value_new_string(ptr::null()) }.is_null());

    let invalid = CString::new(vec![b'h', 0xff]).expect("no interior NUL");
    assert!(unsafe { cortex_value_new_string(invalid.as_ptr()) }.is_null());

    // Freeing null is allowed, and every handle survives its own free.
    unsafe {
        cortex_value_free(ptr::null_mut());
        for _ in 0..4 {
            let value = cortex_value_new_string(c("temporary").as_ptr());
            assert!(!value.is_null());
            cortex_value_free(value);
        }
        cortex_value_free(cortex_value_new_null());
        cortex_value_free(cortex_value_new_bool(1));
        cortex_value_free(cortex_value_new_float(0.5));
    }
}
