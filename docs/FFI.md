# C ABI and Python embedding

`cortex-ffi` is the audited `unsafe` boundary of the workspace: it wraps the safe
`cortex-runtime` REPL session in a stable C ABI so C, C++, Python, Node and other
hosts can embed the language. Every other crate keeps `#![forbid(unsafe_code)]`.

Two ways to embed Cortex natively ship today:

| Host | Artifact | Entry point |
| --- | --- | --- |
| C, C++, Rust-free toolchains | `libcortex_ffi.so` / `.dylib` / `.dll`, `libcortex_ffi.a` | `crates/cortex-ffi/include/cortex_ffi.h` |
| Python | `python/cortex_ffi` (pure `ctypes`, no PyO3, no build step) | `CortexEngine` |

Browser and Node hosts use the WASM bridge described at the end of this page.

## Build

```bash
cargo build -p cortex-ffi            # debug
cargo build --release -p cortex-ffi  # release
```

The crate produces three artifacts in `target/<profile>/`:

- `libcortex_ffi.so` (Linux), `libcortex_ffi.dylib` (macOS), `cortex_ffi.dll`
  (Windows) — the shared library to `dlopen` or link with `-lcortex_ffi`;
- `libcortex_ffi.a` — the static library for self-contained binaries;
- `libcortex_ffi.rlib` — only so the Rust ABI tests can link the exports.

## The engine

An engine owns one VM, one module and one heap. Definitions from one
`cortex_engine_eval` call stay visible to the next, exactly like the native REPL,
until `cortex_engine_reset` or `cortex_engine_free`. A
`cortex_engine_eval_bytecode` call is the exception: a precompiled module
replaces the engine's whole definition set, so anything defined before it is
gone.

```c
typedef struct cortex_engine cortex_engine_t;   /* opaque */
```

| Function | Purpose |
| --- | --- |
| `cortex_engine_t *cortex_engine_new(void)` | Create an engine; `NULL` if allocation fails. |
| `void cortex_engine_free(cortex_engine_t *engine)` | Free it; `NULL` is ignored. |
| `int32_t cortex_engine_eval(cortex_engine_t *engine, const char *name, const char *source)` | Evaluate one snippet; `name` labels diagnostics, `source` is Cortex source. |
| `int32_t cortex_engine_eval_bytecode(cortex_engine_t *engine, const uint8_t *bytes, size_t len)` | Run a precompiled module; see [Running precompiled bytecode](#running-precompiled-bytecode). |
| `int32_t cortex_engine_call(cortex_engine_t *engine, const char *name, const cortex_value_t *const *args, size_t argc)` | Call a top-level function with primitive arguments; see [Calling a function with values](#calling-a-function-with-values). |
| `void cortex_engine_reset(cortex_engine_t *engine)` | Drop definitions, heap values, output and error. |
| `const uint8_t *cortex_engine_output_ptr(const cortex_engine_t *engine)` | Output of the last eval or call; `NULL` when empty. |
| `size_t cortex_engine_output_len(const cortex_engine_t *engine)` | Length of that output in bytes. |
| `const char *cortex_engine_error_code(const cortex_engine_t *engine)` | Machine-readable code of the last eval or call; `""` on success. |
| `const char *cortex_engine_error_message(const cortex_engine_t *engine)` | Human-readable message of the last eval or call; `""` on success. |
| `const char *cortex_engine_version(void)` | Library version, a static string. |
| `uint32_t cortex_engine_abi_version(void)` | ABI generation of the loaded library; compare it with `CORTEX_FFI_ABI_VERSION`. |

Output is the text the snippet wrote (`show` and friends) plus the value of a
trailing expression, newline-terminated, matching the CLI REPL:

| Snippet | Status | Output |
| --- | --- | --- |
| `show 2 + 2` | `CORTEX_OK` | `4\n` |
| `2 + 2` | `CORTEX_OK` | `4\n` |
| `set total to 40` | `CORTEX_OK` | `` |
| `show missing_value` | `CORTEX_ERROR_EVAL` | `` |

## Calling a function with values

`cortex_engine_call` calls a top-level function by name with primitive
arguments, so a host never has to build Cortex source text. Define the function
first — usually with `cortex_engine_eval` — then build one opaque value handle per
argument and pass an array of them:

```c
typedef struct cortex_value cortex_value_t;   /* opaque */
```

| Function | Purpose |
| --- | --- |
| `cortex_value_t *cortex_value_new_null(void)` | A `null` argument. |
| `cortex_value_t *cortex_value_new_bool(int32_t value)` | A boolean; `0` is `false`, anything else is `true`. |
| `cortex_value_t *cortex_value_new_int(int64_t value)` | A 64-bit integer. |
| `cortex_value_t *cortex_value_new_float(double value)` | A double-precision float. |
| `cortex_value_t *cortex_value_new_string(const char *text)` | A string, copied into the handle. |
| `void cortex_value_free(cortex_value_t *value)` | Free one handle; `NULL` is ignored. |
| `int32_t cortex_engine_call(cortex_engine_t *engine, const char *name, const cortex_value_t *const *args, size_t argc)` | Call `name` with `argc` arguments. |

Every constructor returns `NULL` when it cannot build the value: allocation
failed, the text pointer was `NULL`, or the text was not valid UTF-8.

The call contract matches `eval`:

| Call | Status | Output |
| --- | --- | --- |
| `add(2, 3)` after `func add(a, b) { return a + b }` | `CORTEX_OK` | `5\n` |
| `echo("hi")` after `func echo(text) { return text }` | `CORTEX_OK` | `hi\n` |
| `missing_function(1)` | `CORTEX_ERROR_EVAL` (`CTX003`) | `` |
| `add(2)` | `CORTEX_ERROR_EVAL` (`CTX302`) | `` |
| `add` with a `NULL` element in `args` | `CORTEX_ERROR_INVALID_ARGUMENT` | `` |

Limits and validation:

- `argc` is capped at `CORTEX_MAX_CALL_ARGS` (64). A larger count returns
  `CORTEX_ERROR_INVALID_ARGUMENT` before the array is read, so a wrong `argc`
  can never walk off the end of the host's array.
- With `argc > 0`, `args` must be non-null and every element must be a live
  value handle; a null array or a null element returns
  `CORTEX_ERROR_INVALID_ARGUMENT` and names the offending index.
- `name` must be NUL-terminated UTF-8. An unknown name is a normal eval failure
  (`CTX003`), not an argument error.

Ownership: the engine copies each argument into its own heap during the call and
never takes ownership of a handle. Free every handle with `cortex_value_free`
after the call returns; a handle can be reused for several calls, and freeing it
twice is a host bug. The output, error-code and error-message pointers follow the
same lifetime rules as `eval`: valid until the next eval, call, reset or free on
that engine.

## Running precompiled bytecode

`cortex_engine_eval_bytecode` runs a module written by the Cortex bytecode writer
(`cortex_bytecode::serialize`, the same container `cortex build --emit bytecode`
writes to a `.cortexc` file) instead of parsing source text. A host ships a
prebuilt program, or a toolchain hands a compiled module to the runtime, without
shipping the compiler.

```c
#include <stdio.h>
#include <stdlib.h>
#include <cortex_ffi.h>

int main(void) {
    cortex_engine_t *engine = cortex_engine_new();
    if (engine == NULL) {
        return 1;
    }

    FILE *file = fopen("hello.cortexc", "rb");
    fseek(file, 0, SEEK_END);
    long length = ftell(file);
    fseek(file, 0, SEEK_SET);
    uint8_t *bytes = malloc((size_t)length);
    fread(bytes, 1, (size_t)length, file);
    fclose(file);

    int32_t status = cortex_engine_eval_bytecode(engine, bytes, (size_t)length);
    free(bytes);
    if (status != CORTEX_OK) {
        fprintf(stderr, "%s: %s\n", cortex_engine_error_code(engine),
                cortex_engine_error_message(engine));
        cortex_engine_free(engine);
        return 1;
    }
    fwrite(cortex_engine_output_ptr(engine), 1,
           cortex_engine_output_len(engine), stdout);
    cortex_engine_free(engine);
    return 0;
}
```

```python
from cortex_ffi import CortexEngine

with CortexEngine() as engine:
    with open("hello.cortexc", "rb") as file:
        print(engine.eval_bytecode(file.read()), end="")
```

Replacement semantics: a module is not merged into the session. The engine
builds a fresh VM for it, so definitions, globals, heap values and frames from
earlier `eval` or `call` work are dropped, and the module's own `main` runs once.
The engine keeps its limits (heap size, call depth, timeout) and its output
capture, so `cortex_engine_output_ptr` / `_len`, `cortex_engine_error_code` and
`cortex_engine_error_message` behave exactly as they do after `eval`.

What the engine does with the buffer:

- `len` above `CORTEX_MAX_BYTECODE_BYTES` (64 MiB) returns
  `CORTEX_ERROR_INVALID_ARGUMENT` before the buffer is read, so a wrong length
  cannot make the engine walk through memory.
- A `NULL` buffer with `len > 0` returns `CORTEX_ERROR_INVALID_ARGUMENT`.
- `len == 0` never dereferences the pointer: it reaches the deserializer, which
  reports its malformed-container diagnostic.
- Malformed, truncated, mis-versioned or unverifiable bytes return
  `CORTEX_ERROR_EVAL` with a `CTX204` diagnostic and nothing runs. A module that
  deserializes but fails verification — a broken line table, a missing `Return`,
  an out-of-range jump — is rejected the same way, before any instruction runs.
- A runtime failure inside the module is a normal eval failure: `CORTEX_ERROR_EVAL`
  with the module's diagnostic code. Bytecode carries no source text, so the
  diagnostic reports a line and column but no source excerpt.

After a successful bytecode run the module's functions are callable with
`cortex_engine_call`, because the engine rebuilds its function-name table from
the module's function table. The container does not record which protos are
methods, so method names land in that table too and the engine keeps no method
dispatch table: a bytecode module starts a fresh definition set, so define and
call what you need from one module.

Bytecode is never part of the `cortex_value_t` argument API: value handles carry
only null, bool, int, float and string.

One tiny module is committed so both suites cover the success path without
compiling anything at test time: `python/tests/fixtures/hello.cortexc` is
`show 2 + 2` (147 bytes) and must print `4\n`. The Python suite runs it through
`CortexEngine.eval_bytecode` and checks that it replaced the engine's earlier
definitions; `crates/cortex-ffi/tests/abi.rs` loads the same file, so a
container-version bump fails loudly instead of silently rot. Regenerate it when
the format changes:

```bash
printf 'show 2 + 2\n' > /tmp/hello.cx
cortex build /tmp/hello.cx --emit bytecode --output python/tests/fixtures/hello.cortexc
```

## Error contract

| Status | Value | Meaning |
| --- | --- | --- |
| `CORTEX_OK` | 0 | Success; captured output (possibly empty) is available. |
| `CORTEX_ERROR_EVAL` | 1 | The snippet failed to compile or run. |
| `CORTEX_ERROR_INVALID_ARGUMENT` | 2 | Null handle, null string or a string that is not valid UTF-8. |
| `CORTEX_ERROR_PANIC` | 3 | The runtime panicked; the panic was caught at the boundary. |

`cortex_engine_error_code` returns a Cortex diagnostic code such as `CTX003` for
compile and runtime failures, or one of these stable tokens for the failures that
are not diagnostics:

| Token | Status |
| --- | --- |
| `CORTEX_FFI_INVALID_ARGUMENT` | 2 |
| `CORTEX_FFI_EVAL_FAILED` | 1 (a failure with no diagnostic) |
| `CORTEX_FFI_PANIC` | 3 |

`cortex_engine_error_message` returns one line per diagnostic, `CODE: message`,
with `(line N)` when the diagnostic has a line. The message always contains the
code. Diagnostic codes are documented in [`DIAGNOSTICS.md`](DIAGNOSTICS.md).

A bytecode container that cannot be deserialized or verified reports `CTX204`
with status `CORTEX_ERROR_EVAL`, so a host can tell "the module is broken" apart
from "the program failed at runtime".

No Rust panic ever unwinds across the boundary: every entry point wraps its work
in `catch_unwind` and reports `CORTEX_ERROR_PANIC`. A caught panic still runs the
process-wide panic hook, so the panic text reaches stderr unless the host
installs its own hook.

## Ownership, lifetimes and threading

- Every pointer the ABI returns is owned by the library or by the engine. Copy
  it; never `free()` it. Value handles from the `cortex_value_new_*` functions
  are the exception: the host owns those and frees each one with
  `cortex_value_free`.
- Output, error-code and error-message pointers stay valid until the next eval,
  call, bytecode run, reset or free on that engine. The version pointer is
  static.
- `cortex_engine_output_ptr` returns `NULL` when there is no output. Always read
  `cortex_engine_output_len` first.
- An engine owns a single-threaded VM. Use one engine per thread, or serialise
  calls with a lock; different engines are independent.
- Every entry point tolerates a `NULL` engine: accessors return `NULL`/`0`,
  `reset` and `free` do nothing, and `eval`, `eval_bytecode` and `call` return
  `CORTEX_ERROR_INVALID_ARGUMENT`.
- Arguments are NUL-terminated UTF-8. Text containing an interior NUL cannot be
  passed through the C ABI.

## ABI versioning

`CORTEX_FFI_ABI_VERSION` in the header is the ABI generation (currently `1`), and
`cortex_engine_version()` reports the crate version. Adding functions, error
codes or header macros is backwards compatible and keeps the ABI version; renaming
functions, changing signatures, changing pointer ownership or changing struct
layout requires a bump.

`cortex_engine_abi_version()` is the runtime half of that contract: it returns
the generation of the library the host actually loaded. A host compares it with
the `CORTEX_FFI_ABI_VERSION` it compiled against and refuses to call the rest of
the ABI when the two differ, so a mismatch fails with a clear message instead of
a crash or a wrong result:

```c
if (cortex_engine_abi_version() != CORTEX_FFI_ABI_VERSION) {
    fputs("cortex_ffi: ABI version mismatch\n", stderr);
    return 1;
}
```

## C example

```c
#include <stdio.h>
#include <cortex_ffi.h>

int main(void) {
    cortex_engine_t *engine = cortex_engine_new();
    if (engine == NULL) {
        fputs("cannot create engine\n", stderr);
        return 1;
    }
    if (cortex_engine_eval(engine, "<c>", "show 2 + 2") != CORTEX_OK) {
        fprintf(stderr, "%s: %s\n", cortex_engine_error_code(engine),
                cortex_engine_error_message(engine));
        cortex_engine_free(engine);
        return 1;
    }
    fwrite(cortex_engine_output_ptr(engine), 1, cortex_engine_output_len(engine), stdout);
    cortex_engine_free(engine);
    return 0;
}
```

```bash
cargo build -p cortex-ffi
cc example.c -I crates/cortex-ffi/include -L target/debug -lcortex_ffi -o example
LD_LIBRARY_PATH=target/debug ./example   # prints 4
```

Calling a function with values instead of source:

```c
#include <stdio.h>
#include <cortex_ffi.h>

int main(void) {
    cortex_engine_t *engine = cortex_engine_new();
    if (engine == NULL) {
        fputs("cannot create engine\n", stderr);
        return 1;
    }
    if (cortex_engine_eval(engine, "<c>", "func add(a, b) {\n  return a + b\n}") != CORTEX_OK) {
        fprintf(stderr, "%s: %s\n", cortex_engine_error_code(engine),
                cortex_engine_error_message(engine));
        cortex_engine_free(engine);
        return 1;
    }

    cortex_value_t *two = cortex_value_new_int(2);
    cortex_value_t *three = cortex_value_new_int(3);
    if (two == NULL || three == NULL) {
        fputs("cannot allocate a value\n", stderr);
        cortex_value_free(two);
        cortex_value_free(three);
        cortex_engine_free(engine);
        return 1;
    }
    const cortex_value_t *args[2] = { two, three };
    if (cortex_engine_call(engine, "add", args, 2) != CORTEX_OK) {
        fprintf(stderr, "%s: %s\n", cortex_engine_error_code(engine),
                cortex_engine_error_message(engine));
    } else {
        fwrite(cortex_engine_output_ptr(engine), 1,
               cortex_engine_output_len(engine), stdout);   /* 5\n */
    }

    cortex_value_free(two);
    cortex_value_free(three);
    cortex_engine_free(engine);
    return 0;
}
```

The same program also runs through `cortex_engine_call` with a string:
`cortex_value_new_string("hello")` passes the six characters, never Cortex
source, so a host can forward user input without escaping it.

For a static link use `target/debug/libcortex_ffi.a` and the platform libraries
it needs (`-lpthread -ldl -lm` on Linux, `-lpthread` on macOS).

## Python

`python/` holds a pure `ctypes` client: no compiler, no PyO3, no wheel-native
dependency. It loads the shared library at runtime.

```bash
cargo build -p cortex-ffi
export CORTEX_FFI_LIBRARY=$PWD/target/debug/libcortex_ffi.so
export PYTHONPATH=$PWD/python
python3 -c 'from cortex_ffi import CortexEngine; print(CortexEngine().eval("show 6 * 7"), end="")'
```

```python
from cortex_ffi import CortexEngine, CortexError

with CortexEngine() as engine:          # close() runs on exit
    engine.eval("set total to 40")      # definitions persist
    print(engine.eval("show total + 2"), end="")   # 42
    engine.reset()                      # forget everything
    try:
        engine.eval("show missing_value")
    except CortexError as error:
        print(error.code, error.error_code, error.message)   # 1 CTX003 ...
```

```python
from cortex_ffi import CortexEngine

with CortexEngine() as engine:
    engine.eval("func add(a, b) {\n  return a + b\n}")
    engine.eval("func echo(text) {\n  return text\n}")
    print(engine.call("add", 2, 3), end="")     # 5
    print(engine.call("echo", "hi"), end="")    # hi
```

- `CortexEngine(library=None)` — context manager with `eval(source, name="<python>")`,
  `eval_bytecode(data)`, `call(name, *args)`, `output()`, `reset()`, `close()`
  and `closed`.
- `eval` returns the captured output and raises `CortexError` on failure.
  `CortexError` carries `code` (the ABI status), `error_code` (the diagnostic
  token) and `message`.
- `eval_bytecode(data)` runs a precompiled module, replacing the engine's
  definitions, and returns its captured output. `data` must be `bytes` or
  `bytearray`; any other type raises `TypeError`, including `memoryview`. Empty
  payloads and malformed modules raise `CortexError` with `code == ERROR_EVAL`
  and `error_code == "CTX204"`. Buffers above `cortex_ffi.MAX_BYTECODE_BYTES`
  (64 MiB) raise `CortexError` with `code == ERROR_INVALID_ARGUMENT`.
- `call(name, *args)` invokes a function the engine already defines and returns
  its captured output, exactly like `eval`. Arguments must be `None`, `bool`,
  `int`, `float` or `str`; any other type raises `TypeError`. Integers must fit
  in 64 bits (`ValueError` otherwise) and strings cannot contain a NUL byte
  (`CortexError` with `code == ERROR_INVALID_ARGUMENT`). The client builds one
  value handle per argument and frees it before returning, so a failed call
  leaks nothing. At most `cortex_ffi.MAX_CALL_ARGS` (64) arguments are accepted.
- Library discovery: the `library` argument, then `CORTEX_FFI_LIBRARY`, then
  `ctypes.util.find_library("cortex_ffi")`. A missing or incompatible library
  raises `CortexError` with `code == LIBRARY_NOT_FOUND` (`-1`); a closed engine
  raises with `code == ENGINE_UNAVAILABLE` (`-2`). Negative codes are client-side
  and never come from the C library.
- `cortex_ffi.version()` returns the loaded library's version, and
  `cortex_ffi.__version__` the Python package version.
- `cortex_ffi.abi_version()` returns the ABI generation of the loaded library
  (`1`); compare it with the generation the client expects before calling in.

Install it like any pure-Python package, or just add `python/` to `PYTHONPATH`:

```bash
pip install ./python
```

## Node and the browser: the WASM bridge

There is no N-API addon yet. Node and browser hosts embed Cortex through
`cortex-wasm`, which compiles the VM and standard library to
`wasm32-unknown-unknown` and exports a small C-style surface. `crates/cortex-web`
ships the built module as `crates/cortex-web/assets/cortex_wasm.wasm`, and
`docs/playground/app.js` is the reference JavaScript loader.

| Export | Purpose |
| --- | --- |
| `cortex_alloc(len)` | Allocate `len` bytes in WASM memory; returns the pointer. |
| `cortex_dealloc(ptr, len)` | Free a buffer from `cortex_alloc`. |
| `cortex_run_source(ptr, len)` | Run Cortex source from UTF-8 bytes; returns `0` on success. |
| `cortex_run(ptr, len)` | Run precompiled bytecode. |
| `cortex_push_input(ptr, len)` | Queue a line for `read_line`. |
| `cortex_output_ptr()` / `cortex_output_len()` | Read the captured output. |
| `cortex_canvas_ptr()` / `_len()` / `_width()` / `_height()` | Read the RGBA canvas buffer. |
| `cortex_dispatch(handler_ptr, handler_len, payload_ptr, payload_len)` | Run a registered host handler with a payload. |

```js
const bytes = await fs.readFile("crates/cortex-web/assets/cortex_wasm.wasm");
const { instance } = await WebAssembly.instantiate(bytes, {
  env: { /* js_web_render, js_web_fetch, js_random_bytes, ... */ },
});
const wasm = instance.exports;
const memory = wasm.memory;
const encoder = new TextEncoder();
const decoder = new TextDecoder();

function runSource(source) {
  const data = encoder.encode(source);
  const pointer = wasm.cortex_alloc(data.length);
  new Uint8Array(memory.buffer, pointer, data.length).set(data);
  const status = wasm.cortex_run_source(pointer, data.length);
  wasm.cortex_dealloc(pointer, data.length);
  const output = decoder.decode(
    new Uint8Array(memory.buffer, wasm.cortex_output_ptr(), wasm.cortex_output_len()),
  );
  return { status, output };
}
```

The WASM module needs its host imports (`js_web_*`, timers, random bytes); see
`crates/cortex-wasm/src/lib.rs` and [`WEB.md`](WEB.md) for the full list and
[`HOST_IO.md`](HOST_IO.md) for what the browser host does not provide. The WASM
runtime is browser-shaped: file I/O is unavailable, the engine is a
thread-local singleton, and there is no persistent engine handle. A Node host
that needs a persistent engine and real file I/O should load `libcortex_ffi`
through a generic FFI loader (`koffi`, `ffi-napi`, `node-ffi-rs`) instead; a
first-class N-API addon is a later slice of #499.

## Testing

```bash
cargo test -p cortex-ffi          # Rust ABI tests: success, persistence, errors, reset, free, call, bytecode
cargo test -p cortex-runtime      # ReplSession::call and ReplSession::eval_bytecode
bash scripts/test-ffi-python.sh   # builds the cdylib and runs the ctypes tests
```

`scripts/test-ffi-python.sh` exits `0` with an explanation when no Python
interpreter is installed, so it is safe to call from CI on a bare Rust image.
The Python suite reads the committed `python/tests/fixtures/hello.cortexc`, and
`the_committed_bytecode_fixture_still_runs` loads the same file from Rust, so the
fixture is checked even on a Rust-only runner.

## Not in this slice

Tracked by #499: host callbacks (Cortex calling back into the embedding
language), composite value handles (lists, dicts, class instances), a
self-contained wheel (PyO3/maturin), a Node N-API addon, header generation from a
single definition, and the capability table from the v3 design notes
(section 5.9).
