"""Python client for the Cortex C ABI.

Pure ``ctypes``: no compiler, no PyO3, no build step. Build the shared library
with ``cargo build -p cortex-ffi`` and either point ``CORTEX_FFI_LIBRARY`` at it
or install it where the platform loader finds it.

    from cortex_ffi import CortexEngine

    with CortexEngine() as engine:
        engine.eval("set total to 40")
        print(engine.eval("show total + 2"), end="")  # 42

The engine keeps definitions between ``eval`` calls, exactly like the native
REPL. ``eval`` returns the captured output of the snippet (``show`` output plus
the value of a trailing expression); a failed snippet raises :class:`CortexError`
carrying the ABI status code and the Cortex diagnostic code.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os

__all__ = [
    "CortexEngine",
    "CortexError",
    "ENGINE_UNAVAILABLE",
    "ERROR_EVAL",
    "ERROR_INVALID_ARGUMENT",
    "ERROR_PANIC",
    "LIBRARY_NOT_FOUND",
    "OK",
    "abi_version",
    "load_library",
    "version",
]

__version__ = "4.2.7"

# Status codes returned by cortex_engine_eval.
OK = 0
ERROR_EVAL = 1
ERROR_INVALID_ARGUMENT = 2
ERROR_PANIC = 3

# Client-side codes, never returned by the C library.
LIBRARY_NOT_FOUND = -1
ENGINE_UNAVAILABLE = -2

LIBRARY_ENV = "CORTEX_FFI_LIBRARY"

_LIBRARY_HELP = (
    "set CORTEX_FFI_LIBRARY to the path of libcortex_ffi.so, libcortex_ffi.dylib "
    "or cortex_ffi.dll (built by `cargo build -p cortex-ffi`), or install it where "
    "the platform loader can find it"
)


class CortexError(Exception):
    """A Cortex failure.

    ``code`` is the ABI status (or a negative client-side code), ``error_code`` is
    the machine-readable token from ``cortex_engine_error_code`` (for example
    ``CTX003``) and ``message`` is the human-readable text.
    """

    def __init__(self, message, code=ERROR_EVAL, error_code=""):
        super().__init__(message)
        self.code = code
        self.error_code = error_code
        self.message = message


def _configure(library):
    """Declares the ABI signatures on a loaded library."""
    library.cortex_engine_new.restype = ctypes.c_void_p
    library.cortex_engine_new.argtypes = []
    library.cortex_engine_free.restype = None
    library.cortex_engine_free.argtypes = [ctypes.c_void_p]
    library.cortex_engine_eval.restype = ctypes.c_int32
    library.cortex_engine_eval.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
    ]
    library.cortex_engine_reset.restype = None
    library.cortex_engine_reset.argtypes = [ctypes.c_void_p]
    library.cortex_engine_output_ptr.restype = ctypes.c_void_p
    library.cortex_engine_output_ptr.argtypes = [ctypes.c_void_p]
    library.cortex_engine_output_len.restype = ctypes.c_size_t
    library.cortex_engine_output_len.argtypes = [ctypes.c_void_p]
    library.cortex_engine_error_code.restype = ctypes.c_char_p
    library.cortex_engine_error_code.argtypes = [ctypes.c_void_p]
    library.cortex_engine_error_message.restype = ctypes.c_char_p
    library.cortex_engine_error_message.argtypes = [ctypes.c_void_p]
    library.cortex_engine_version.restype = ctypes.c_char_p
    library.cortex_engine_version.argtypes = []
    library.cortex_engine_abi_version.restype = ctypes.c_uint32
    library.cortex_engine_abi_version.argtypes = []


def load_library(path=None):
    """Loads the Cortex shared library.

    Looks at ``path``, then ``CORTEX_FFI_LIBRARY``, then the platform loader.
    Raises :class:`CortexError` with ``code == LIBRARY_NOT_FOUND`` when the
    library cannot be found or loaded.
    """
    candidate = path or os.environ.get(LIBRARY_ENV) or ctypes.util.find_library("cortex_ffi")
    if not candidate:
        raise CortexError(
            "cannot find the Cortex shared library; " + _LIBRARY_HELP,
            code=LIBRARY_NOT_FOUND,
            error_code="CORTEX_FFI_LIBRARY_NOT_FOUND",
        )
    try:
        library = ctypes.CDLL(candidate)
    except OSError as error:
        raise CortexError(
            "cannot load the Cortex shared library {!r}: {}; {}".format(
                candidate, error, _LIBRARY_HELP
            ),
            code=LIBRARY_NOT_FOUND,
            error_code="CORTEX_FFI_LIBRARY_NOT_FOUND",
        ) from error
    return _prepare(library, repr(candidate))


def _prepare(library, label):
    """Declares the ABI signatures, rejecting a library that lacks them."""
    try:
        _configure(library)
    except AttributeError as error:
        raise CortexError(
            "{} is not a Cortex FFI library: {}".format(label, error),
            code=LIBRARY_NOT_FOUND,
            error_code="CORTEX_FFI_LIBRARY_INCOMPATIBLE",
        ) from error
    return library


def _decode(value):
    return "" if value is None else value.decode("utf-8", "replace")


class CortexEngine:
    """A persistent Cortex engine.

    Use it as a context manager or call :meth:`close` when finished. A single
    engine owns a single-threaded VM, so do not share one between threads.
    """

    def __init__(self, library=None):
        self._library = (
            load_library() if library is None else _prepare(library, "the supplied library")
        )
        self._engine = self._library.cortex_engine_new()
        if not self._engine:
            self._engine = None
            raise CortexError(
                "cortex_engine_new() returned null",
                code=ENGINE_UNAVAILABLE,
                error_code="CORTEX_FFI_ENGINE_UNAVAILABLE",
            )

    def eval(self, source, name="<python>"):
        """Evaluates one snippet and returns its captured output."""
        engine = self._require_engine()
        source_bytes = source.encode("utf-8")
        name_bytes = name.encode("utf-8")
        for label, encoded in (("source", source_bytes), ("name", name_bytes)):
            if b"\0" in encoded:
                raise CortexError(
                    "{} contains a NUL byte, which the C ABI cannot carry".format(label),
                    code=ERROR_INVALID_ARGUMENT,
                    error_code="CORTEX_FFI_INVALID_ARGUMENT",
                )
        status = self._library.cortex_engine_eval(engine, name_bytes, source_bytes)
        if status != OK:
            raise CortexError(self._error_message(), code=status, error_code=self._error_code())
        return self.output()

    def output(self):
        """Returns the output captured by the last eval."""
        engine = self._require_engine()
        length = self._library.cortex_engine_output_len(engine)
        if not length:
            return ""
        pointer = self._library.cortex_engine_output_ptr(engine)
        if not pointer:
            return ""
        return ctypes.string_at(pointer, length).decode("utf-8", "replace")

    def reset(self):
        """Discards definitions, heap values, output and error."""
        engine = self._require_engine()
        self._library.cortex_engine_reset(engine)

    def close(self):
        """Frees the engine. Calling it twice is safe."""
        engine, self._engine = self._engine, None
        if engine:
            self._library.cortex_engine_free(engine)

    @property
    def closed(self):
        """True once the engine has been closed."""
        return self._engine is None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:  # interpreter shutdown or a partially built instance
            pass

    def _require_engine(self):
        if self._engine is None:
            raise CortexError(
                "the engine is closed",
                code=ENGINE_UNAVAILABLE,
                error_code="CORTEX_FFI_ENGINE_CLOSED",
            )
        return self._engine

    def _error_code(self):
        return _decode(self._library.cortex_engine_error_code(self._engine))

    def _error_message(self):
        message = _decode(self._library.cortex_engine_error_message(self._engine))
        return message or "the snippet failed without a message"


def version(library=None):
    """Returns the version of the loaded Cortex library."""
    library = load_library() if library is None else _prepare(library, "the supplied library")
    return _decode(library.cortex_engine_version())


def abi_version(library=None):
    """Returns the ABI generation of the loaded Cortex library.

    Compare it with the ABI version the host was built against and refuse to use
    a library that reports a different one.
    """
    library = load_library() if library is None else _prepare(library, "the supplied library")
    return library.cortex_engine_abi_version()
