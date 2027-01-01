/*
 * cortex_ffi.h - C ABI for embedding the Cortex runtime.
 *
 * Link against libcortex_ffi.so (cdylib) or libcortex_ffi.a (staticlib) and
 * include this header. The ABI is C99, name-mangled for C++ with extern "C",
 * and has no dependency on a Rust toolchain at the call site.
 *
 *   ABI version: CORTEX_FFI_ABI_VERSION (bumped only for breaking changes)
 *   Runtime ABI check: cortex_engine_abi_version()
 *   Library version: cortex_engine_version()
 *
 * Lifecycle
 * ---------
 *   cortex_engine_t *engine = cortex_engine_new();   // null on failure
 *   int32_t status = cortex_engine_eval(engine, "<host>", "show 2 + 2");
 *   // read output with cortex_engine_output_ptr/_len, or the error with
 *   // cortex_engine_error_code/_message
 *   cortex_engine_free(engine);
 *
 * An engine keeps one VM, one module and one heap across eval calls, so
 * definitions from one snippet are visible to the next. cortex_engine_reset()
 * discards them.
 *
 * Calling a function
 * ------------------
 * cortex_engine_call() invokes a top-level function by name with primitive
 * arguments instead of evaluating source text. Build one opaque value handle per
 * argument, pass an array of them, and free every handle afterwards:
 *
 *   cortex_engine_eval(engine, "<host>", "func add(a, b) {\n  return a + b\n}");
 *
 *   cortex_value_t *two = cortex_value_new_int(2);
 *   cortex_value_t *three = cortex_value_new_int(3);
 *   const cortex_value_t *args[2] = { two, three };
 *   int32_t status = cortex_engine_call(engine, "add", args, 2);
 *   // status == CORTEX_OK and the output is "5\n"
 *
 *   cortex_value_free(two);
 *   cortex_value_free(three);
 *
 * Supported argument types are null, bool, int, float and string, one
 * constructor each. At most CORTEX_MAX_CALL_ARGS arguments are accepted; a
 * larger count is rejected before the array is read. Arguments are copied into
 * the engine's heap during the call: the engine never takes ownership of a
 * handle, so the host frees each one with cortex_value_free().
 *
 * Running precompiled bytecode
 * ----------------------------
 * cortex_engine_eval_bytecode() runs a module serialized by the Cortex
 * bytecode writer (cortex_bytecode::serialize) instead of parsing source text.
 * That is how a host ships a prebuilt program, or a toolchain hands a compiled
 * module to the runtime:
 *
 *   // `module.ctbc` holds bytes written by cortex_bytecode::serialize.
 *   size_t length = 0;
 *   uint8_t *bytes = read_file("module.ctbc", &length);
 *   int32_t status = cortex_engine_eval_bytecode(engine, bytes, length);
 *   // status == CORTEX_OK; read the output like an eval
 *
 * A bytecode module replaces the engine's whole definition set: the engine
 * builds a fresh VM for it, so definitions, heap values and frames from earlier
 * evals are gone. The engine's limits and capture behaviour are unchanged.
 * Malformed, truncated or unverifiable bytes are reported as
 * CORTEX_ERROR_EVAL with a CTX204 diagnostic; nothing is executed. A NULL
 * buffer with a non-zero length, or a length above CORTEX_MAX_BYTECODE_BYTES,
 * is rejected with CORTEX_ERROR_INVALID_ARGUMENT before the buffer is read. A
 * length of zero reaches the deserializer and reports its malformed-container
 * diagnostic, so it never dereferences the pointer.
 *
 * Status codes
 * ------------
 *   CORTEX_OK                     0  success; captured output is available
 *   CORTEX_ERROR_EVAL             1  the snippet failed to compile or run
 *   CORTEX_ERROR_INVALID_ARGUMENT 2  null handle, null string or non-UTF-8 text
 *   CORTEX_ERROR_PANIC            3  the runtime panicked; it was caught here
 *
 * cortex_engine_error_code() returns a machine-readable token for the last eval
 * or call: a Cortex diagnostic code such as "CTX201", or one of
 * "CORTEX_FFI_INVALID_ARGUMENT", "CORTEX_FFI_EVAL_FAILED", "CORTEX_FFI_PANIC".
 * It returns "" after a successful eval or call.
 *
 * Ownership and threading
 * -----------------------
 *   - Every pointer returned by this API is owned by the library or the engine.
 *     Callers must copy it immediately and must never free() it. Value handles
 *     from cortex_value_new_*() are the exception: the caller owns those and
 *     frees each one with cortex_value_free().
 *   - Output, error code and error message pointers stay valid until the next
 *     cortex_engine_eval(), cortex_engine_call(), cortex_engine_reset() or
 *     cortex_engine_free() on the same engine. The version pointer is static and
 *     always valid.
 *   - cortex_engine_output_ptr() returns NULL when there is no output; always
 *     check cortex_engine_output_len() before reading.
 *   - An engine owns a single-threaded VM: use one engine per thread or
 *     serialise access. Different engines are independent.
 *   - Every entry point tolerates a NULL engine. Accessors return NULL or 0,
 *     cortex_engine_reset() and cortex_engine_free() do nothing, and
 *     cortex_engine_eval() and cortex_engine_call() return
 *     CORTEX_ERROR_INVALID_ARGUMENT.
 *   - No Rust panic ever crosses this boundary; it is reported as
 *     CORTEX_ERROR_PANIC. The panic message still reaches stderr through the
 *     process-wide Rust panic hook.
 *
 * Minimal example
 * ---------------
 *   #include <stdio.h>
 *   #include <cortex_ffi.h>
 *
 *   int main(void) {
 *       cortex_engine_t *engine = cortex_engine_new();
 *       if (engine == NULL) {
 *           fputs("cannot create engine\n", stderr);
 *           return 1;
 *       }
 *       if (cortex_engine_eval(engine, "<c>", "show 2 + 2") != CORTEX_OK) {
 *           fprintf(stderr, "%s: %s\n", cortex_engine_error_code(engine),
 *                   cortex_engine_error_message(engine));
 *           cortex_engine_free(engine);
 *           return 1;
 *       }
 *       const uint8_t *output = cortex_engine_output_ptr(engine);
 *       size_t length = cortex_engine_output_len(engine);
 *       fwrite(output, 1, length, stdout);          // prints "4\n"
 *       cortex_engine_free(engine);
 *       return 0;
 *   }
 *
 *   cc example.c -I crates/cortex-ffi/include -L target/debug -lcortex_ffi \
 *      -o example && ./example
 */

#ifndef CORTEX_FFI_H
#define CORTEX_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CORTEX_FFI_ABI_VERSION 1

/* Opaque engine handle. */
typedef struct cortex_engine cortex_engine_t;

/* Opaque primitive call argument handle. */
typedef struct cortex_value cortex_value_t;

/* Largest argument count cortex_engine_call() accepts. */
#define CORTEX_MAX_CALL_ARGS 64

/* Largest bytecode buffer cortex_engine_eval_bytecode() accepts (64 MiB). A
 * larger buffer is rejected before it is deserialized. */
#define CORTEX_MAX_BYTECODE_BYTES (64u * 1024u * 1024u)

enum {
    CORTEX_OK = 0,
    CORTEX_ERROR_EVAL = 1,
    CORTEX_ERROR_INVALID_ARGUMENT = 2,
    CORTEX_ERROR_PANIC = 3
};

/* Creates an engine. Returns NULL if allocation fails. */
cortex_engine_t *cortex_engine_new(void);

/* Frees an engine. Passing NULL does nothing. */
void cortex_engine_free(cortex_engine_t *engine);

/* Evaluates one snippet, keeping earlier definitions. Returns a status code. */
int32_t cortex_engine_eval(cortex_engine_t *engine, const char *name,
                           const char *source);

/* Runs len bytes of precompiled bytecode, replacing the engine's definitions,
 * heap values and frames with a fresh VM for that module. Returns a status code;
 * output and error behave exactly as for cortex_engine_eval(). A NULL buffer
 * with a non-zero len, or a len above CORTEX_MAX_BYTECODE_BYTES, is rejected
 * with CORTEX_ERROR_INVALID_ARGUMENT; len == 0 reports the deserializer's
 * malformed-container diagnostic. */
int32_t cortex_engine_eval_bytecode(cortex_engine_t *engine,
                                    const uint8_t *bytes, size_t len);

/* Calls a top-level function by name with argc primitive arguments. The engine
 * copies the arguments and never takes ownership of the handles, which the host
 * frees with cortex_value_free(). Returns a status code; output and error behave
 * exactly as for cortex_engine_eval(). argc must be <= CORTEX_MAX_CALL_ARGS. */
int32_t cortex_engine_call(cortex_engine_t *engine, const char *name,
                           const cortex_value_t *const *args, size_t argc);

/* Creates a null argument. Returns NULL if allocation fails. */
cortex_value_t *cortex_value_new_null(void);

/* Creates a boolean argument: 0 is false, anything else is true. */
cortex_value_t *cortex_value_new_bool(int32_t value);

/* Creates an integer argument. */
cortex_value_t *cortex_value_new_int(int64_t value);

/* Creates a floating-point argument. */
cortex_value_t *cortex_value_new_float(double value);

/* Creates a string argument by copying text, which must be NUL-terminated UTF-8.
 * Returns NULL for NULL text, invalid UTF-8, or an allocation failure. */
cortex_value_t *cortex_value_new_string(const char *text);

/* Frees a value handle. Every handle must be freed exactly once by the caller;
 * passing NULL does nothing. */
void cortex_value_free(cortex_value_t *value);

/* Discards definitions, heap values, output and error. Passing NULL does nothing. */
void cortex_engine_reset(cortex_engine_t *engine);

/* Captured output of the last eval or call; NULL when there is none. */
const uint8_t *cortex_engine_output_ptr(const cortex_engine_t *engine);

/* Length in bytes of the last eval's or call's captured output. */
size_t cortex_engine_output_len(const cortex_engine_t *engine);

/* Machine-readable error code of the last eval or call; "" on success. */
const char *cortex_engine_error_code(const cortex_engine_t *engine);

/* Human-readable error message of the last eval or call; "" on success. */
const char *cortex_engine_error_message(const cortex_engine_t *engine);

/* Library version as a static NUL-terminated string. */
const char *cortex_engine_version(void);

/* ABI generation of the loaded library. Compare it with the
 * CORTEX_FFI_ABI_VERSION this header defines before calling anything else and
 * refuse to run when the two differ. */
uint32_t cortex_engine_abi_version(void);

#ifdef __cplusplus
}
#endif

#endif /* CORTEX_FFI_H */
