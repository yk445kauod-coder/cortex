#![forbid(unsafe_code)]

pub mod compiler;
pub mod module;
pub mod op;
pub mod verifier;

pub use compiler::{
    ReplCompilation, compile, compile_repl, compile_repl_incremental, compile_with_source,
};
pub use module::{FunctionProto, Module, deserialize, serialize};
pub use op::{Constant, Op};
pub use verifier::verify;

/// Built-in error classes. They form the `catch <Kind>` vocabulary and can be
/// used as base classes (`class MyError inherit ValueError`). `Error` is the
/// root; every other name is a family that `error_kind` reports.
pub const ERROR_CLASS_NAMES: &[&str] = &[
    "Error",
    "ValueError",
    "TypeError",
    "IndexError",
    "RuntimeError",
    "MemoryError",
    "RecursionError",
    "TimeoutError",
    "OverflowError",
    "CancelledError",
];

/// True when `name` is one of the built-in error classes.
pub fn is_error_class(name: &str) -> bool {
    ERROR_CLASS_NAMES.contains(&name)
}
