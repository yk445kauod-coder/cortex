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
 * Status codes
 * ------------
 *   CORTEX_OK                     0  success; captured output is available
 *   CORTEX_ERROR_EVAL             1  the snippet failed to compile or run
 *   CORTEX_ERROR_INVALID_ARGUMENT 2  null handle, null string or non-UTF-8 text
 *   CORTEX_ERROR_PANIC            3  the runtime panicked; it was caught here
 *
 * cortex_engine_error_code() returns a machine-readable token for the last eval:
 * a Cortex diagnostic code such as "CTX201", or one of
 * "CORTEX_FFI_INVALID_ARGUMENT", "CORTEX_FFI_EVAL_FAILED", "CORTEX_FFI_PANIC".
 * It returns "" after a successful eval.
 *
 * Ownership and threading
 * -----------------------
 *   - Every pointer returned by this API is owned by the library or the engine.
 *     Callers must copy it immediately and must never free() it.
 *   - Output, error code and error message pointers stay valid until the next
 *     cortex_engine_eval(), cortex_engine_reset() or cortex_engine_free() on the
 *     same engine. The version pointer is static and always valid.
 *   - cortex_engine_output_ptr() returns NULL when there is no output; always
 *     check cortex_engine_output_len() before reading.
 *   - An engine owns a single-threaded VM: use one engine per thread or
 *     serialise access. Different engines are independent.
 *   - Every entry point tolerates a NULL engine. Accessors return NULL or 0,
 *     cortex_engine_reset() and cortex_engine_free() do nothing, and
 *     cortex_engine_eval() returns CORTEX_ERROR_INVALID_ARGUMENT.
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

/* Discards definitions, heap values, output and error. Passing NULL does nothing. */
void cortex_engine_reset(cortex_engine_t *engine);

/* Captured output of the last eval; NULL when there is none. */
const uint8_t *cortex_engine_output_ptr(const cortex_engine_t *engine);

/* Length in bytes of the last eval's captured output. */
size_t cortex_engine_output_len(const cortex_engine_t *engine);

/* Machine-readable error code of the last eval; "" on success. */
const char *cortex_engine_error_code(const cortex_engine_t *engine);

/* Human-readable error message of the last eval; "" on success. */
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
