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
until `cortex_engine_reset` or `cortex_engine_free`.

```c
typedef struct cortex_engine cortex_engine_t;   /* opaque */
```

| Function | Purpose |
| --- | --- |
| `cortex_engine_t *cortex_engine_new(void)` | Create an engine; `NULL` if allocation fails. |
| `void cortex_engine_free(cortex_engine_t *engine)` | Free it; `NULL` is ignored. |
| `int32_t cortex_engine_eval(cortex_engine_t *engine, const char *name, const char *source)` | Evaluate one snippet; `name` labels diagnostics, `source` is Cortex source. |
| `void cortex_engine_reset(cortex_engine_t *engine)` | Drop definitions, heap values, output and error. |
| `const uint8_t *cortex_engine_output_ptr(const cortex_engine_t *engine)` | Output of the last eval; `NULL` when empty. |
| `size_t cortex_engine_output_len(const cortex_engine_t *engine)` | Length of that output in bytes. |
| `const char *cortex_engine_error_code(const cortex_engine_t *engine)` | Machine-readable code of the last eval; `""` on success. |
| `const char *cortex_engine_error_message(const cortex_engine_t *engine)` | Human-readable message of the last eval; `""` on success. |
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

No Rust panic ever unwinds across the boundary: every entry point wraps its work
in `catch_unwind` and reports `CORTEX_ERROR_PANIC`. A caught panic still runs the
process-wide panic hook, so the panic text reaches stderr unless the host
installs its own hook.

## Ownership, lifetimes and threading

- Every pointer the ABI returns is owned by the library or by the engine. Copy
  it; never `free()` it.
- Output, error-code and error-message pointers stay valid until the next eval,
  reset or free on that engine. The version pointer is static.
- `cortex_engine_output_ptr` returns `NULL` when there is no output. Always read
  `cortex_engine_output_len` first.
- An engine owns a single-threaded VM. Use one engine per thread, or serialise
  calls with a lock; different engines are independent.
- Every entry point tolerates a `NULL` engine: accessors return `NULL`/`0`,
  `reset` and `free` do nothing, and `eval` returns `CORTEX_ERROR_INVALID_ARGUMENT`.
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

- `CortexEngine(library=None)` — context manager with `eval(source, name="<python>")`,
  `output()`, `reset()`, `close()` and `closed`.
- `eval` returns the captured output and raises `CortexError` on failure.
  `CortexError` carries `code` (the ABI status), `error_code` (the diagnostic
  token) and `message`.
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
cargo test -p cortex-ffi          # Rust ABI tests: success, persistence, errors, reset, free
bash scripts/test-ffi-python.sh   # builds the cdylib and runs the ctypes tests
```

`scripts/test-ffi-python.sh` exits `0` with an explanation when no Python
interpreter is installed, so it is safe to call from CI on a bare Rust image.

## Not in this slice

Tracked by #499: `cortex_call` and value handles, host callbacks (Cortex calling
back into the embedding language), a PyO3/maturin wheel, an N-API addon, header
generation from a single definition, and the capability table from the v3 design
notes (section 5.9).
