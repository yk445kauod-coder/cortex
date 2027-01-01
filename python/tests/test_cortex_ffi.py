"""Tests for the ctypes client.

Run them with scripts/test-ffi-python.sh, which builds the shared library and
points CORTEX_FFI_LIBRARY at it. Without that variable the engine tests are
skipped and only the library-discovery tests run.
"""

import ctypes
import os
import pathlib
import re
import unittest
from unittest import mock

import cortex_ffi
from cortex_ffi import (
    ERROR_EVAL,
    ERROR_INVALID_ARGUMENT,
    LIBRARY_NOT_FOUND,
    CortexEngine,
    CortexError,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "python" / "tests" / "fixtures"


def library_available():
    try:
        cortex_ffi.load_library()
    except CortexError:
        return False
    return True


LIBRARY_AVAILABLE = library_available()


@unittest.skipUnless(LIBRARY_AVAILABLE, "the cortex-ffi shared library is not available")
class EngineTests(unittest.TestCase):
    def test_show_captures_output(self):
        with CortexEngine() as engine:
            self.assertEqual(engine.eval("show 2 + 2"), "4\n")

    def test_definitions_persist_across_evals(self):
        with CortexEngine() as engine:
            self.assertEqual(engine.eval("set total to 40"), "")
            self.assertEqual(engine.eval("show total + 2"), "42\n")

    def test_error_carries_status_code_and_diagnostic(self):
        with CortexEngine() as engine:
            with self.assertRaises(CortexError) as caught:
                engine.eval("show missing_value")
            error = caught.exception
            self.assertEqual(error.code, ERROR_EVAL)
            self.assertTrue(
                error.error_code.startswith("CTX"), "unexpected code %r" % error.error_code
            )
            self.assertIn(error.error_code, error.message)
            # The engine keeps working after a failed snippet.
            self.assertEqual(engine.eval("show 1 + 1"), "2\n")

    def test_reset_discards_definitions(self):
        with CortexEngine() as engine:
            self.assertEqual(engine.eval("set kept to 7"), "")
            engine.reset()
            self.assertEqual(engine.output(), "")
            with self.assertRaises(CortexError) as caught:
                engine.eval("show kept")
            self.assertEqual(caught.exception.code, ERROR_EVAL)

    def test_nul_byte_is_rejected(self):
        with CortexEngine() as engine:
            with self.assertRaises(CortexError) as caught:
                engine.eval('show "a\0b"')
            self.assertEqual(caught.exception.code, ERROR_INVALID_ARGUMENT)

    def test_context_manager_closes_the_engine(self):
        with CortexEngine() as engine:
            self.assertFalse(engine.closed)
        self.assertTrue(engine.closed)
        with self.assertRaises(CortexError):
            engine.eval("show 1")
        engine.close()  # closing twice is safe

    def test_call_passes_numbers_and_strings(self):
        with CortexEngine() as engine:
            engine.eval("func add(a, b) {\n  return a + b\n}")
            engine.eval('func echo(text) {\n  return "echo: " + text\n}')
            self.assertEqual(engine.call("add", 2, 3), "5\n")
            self.assertEqual(engine.call("add", -1, 1.5), "0.5\n")
            self.assertEqual(engine.call("echo", "hi"), "echo: hi\n")
            # A string argument is a value, never source text.
            self.assertEqual(engine.call("echo", "1 + 1"), "echo: 1 + 1\n")

    def test_call_keeps_printed_output(self):
        with CortexEngine() as engine:
            engine.eval(
                'func greet(name) {\n  show "hello " + name\n  return name\n}'
            )
            self.assertEqual(engine.call("greet", "world"), "hello world\nworld\n")

    def test_call_reports_an_unknown_function(self):
        with CortexEngine() as engine:
            with self.assertRaises(CortexError) as caught:
                engine.call("missing_function", 1)
            error = caught.exception
            self.assertEqual(error.code, ERROR_EVAL)
            self.assertEqual(error.error_code, "CTX003")
            self.assertIn("missing_function", error.message)
            # The engine still works after a failed call.
            self.assertEqual(engine.eval("show 1 + 1"), "2\n")

    def test_call_rejects_unsupported_types(self):
        with CortexEngine() as engine:
            engine.eval("func identity(value) {\n  return value\n}")
            engine.eval("func describe(value) {\n  return str(value)\n}")
            for bad in ([1, 2], {"a": 1}, object(), b"bytes"):
                with self.assertRaises(TypeError):
                    engine.call("identity", bad)
            # Nothing was leaked or left broken: valid calls still work, and
            # a null argument yields no output, exactly like a null eval value.
            self.assertEqual(engine.call("identity", None), "")
            self.assertEqual(engine.call("describe", None), "null\n")
            self.assertEqual(engine.call("describe", True), "true\n")
            self.assertEqual(engine.call("describe", 2.5), "2.5\n")

    def test_call_rejects_too_many_arguments(self):
        with CortexEngine() as engine:
            engine.eval("func count(*rest) {\n  return len(rest)\n}")
            with self.assertRaises(CortexError) as caught:
                engine.call("count", *range(cortex_ffi.MAX_CALL_ARGS + 1))
            self.assertEqual(caught.exception.code, ERROR_INVALID_ARGUMENT)

    def test_call_requires_an_open_engine(self):
        engine = CortexEngine()
        engine.close()
        with self.assertRaises(CortexError) as caught:
            engine.call("add", 1, 2)
        self.assertEqual(caught.exception.code, cortex_ffi.ENGINE_UNAVAILABLE)

    def test_eval_bytecode_runs_a_compiled_module(self):
        # hello.cortexc is `show 2 + 2`, serialized by cortex_bytecode::serialize.
        data = (FIXTURES / "hello.cortexc").read_bytes()
        self.assertLess(len(data), 1024, "keep the fixture tiny")
        with CortexEngine() as engine:
            engine.eval("set stale to 1")
            self.assertEqual(engine.eval_bytecode(data), "4\n")
            # The module replaced the definitions from the earlier eval.
            with self.assertRaises(CortexError) as caught:
                engine.eval("show stale")
            self.assertEqual(caught.exception.code, ERROR_EVAL)
            # A bytearray payload takes the same path.
            self.assertEqual(engine.eval_bytecode(bytearray(data)), "4\n")

    def test_eval_bytecode_rejects_malformed_payloads(self):
        with CortexEngine() as engine:
            with self.assertRaises(CortexError) as caught:
                engine.eval_bytecode(b"not bytecode at all")
            error = caught.exception
            self.assertEqual(error.code, ERROR_EVAL)
            self.assertEqual(error.error_code, "CTX204")
            self.assertIn("CTX204", error.message)
            # The engine survives a rejected module.
            self.assertEqual(engine.eval("show 1 + 1"), "2\n")

    def test_eval_bytecode_rejects_empty_payloads(self):
        with CortexEngine() as engine:
            for empty in (b"", bytearray()):
                with self.assertRaises(CortexError) as caught:
                    engine.eval_bytecode(empty)
                self.assertEqual(caught.exception.code, ERROR_EVAL)
                self.assertEqual(caught.exception.error_code, "CTX204")
            self.assertEqual(engine.eval("show 2 + 2"), "4\n")

    def test_eval_bytecode_rejects_unsupported_types(self):
        with CortexEngine() as engine:
            for bad in ("show 1", [0, 1], None, 7, memoryview(b"x")):
                with self.assertRaises(TypeError):
                    engine.eval_bytecode(bad)
            self.assertEqual(engine.eval("show 3"), "3\n")

    def test_eval_bytecode_rejects_oversized_payloads(self):
        with CortexEngine() as engine:
            with mock.patch.object(cortex_ffi, "MAX_BYTECODE_BYTES", 8):
                with self.assertRaises(CortexError) as caught:
                    engine.eval_bytecode(b"\0" * 9)
            self.assertEqual(caught.exception.code, ERROR_INVALID_ARGUMENT)
            self.assertEqual(
                caught.exception.error_code, "CORTEX_FFI_INVALID_ARGUMENT"
            )

    def test_eval_bytecode_requires_an_open_engine(self):
        engine = CortexEngine()
        engine.close()
        with self.assertRaises(CortexError) as caught:
            engine.eval_bytecode(b"\0")
        self.assertEqual(caught.exception.code, cortex_ffi.ENGINE_UNAVAILABLE)

    def test_library_version_matches_package(self):
        self.assertEqual(cortex_ffi.version(), cortex_ffi.__version__)

    def test_abi_version_is_one(self):
        self.assertEqual(cortex_ffi.abi_version(), 1)


class LibraryDiscoveryTests(unittest.TestCase):
    def test_missing_path_is_reported(self):
        with self.assertRaises(CortexError) as caught:
            cortex_ffi.load_library("/nonexistent/libcortex_ffi.so")
        self.assertEqual(caught.exception.code, LIBRARY_NOT_FOUND)
        self.assertEqual(caught.exception.error_code, "CORTEX_FFI_LIBRARY_NOT_FOUND")

    def test_environment_variable_selects_the_library(self):
        previous = os.environ.get(cortex_ffi.LIBRARY_ENV)
        os.environ[cortex_ffi.LIBRARY_ENV] = "/nonexistent/libcortex_ffi.so"
        try:
            with self.assertRaises(CortexError) as caught:
                CortexEngine()
        finally:
            if previous is None:
                del os.environ[cortex_ffi.LIBRARY_ENV]
            else:
                os.environ[cortex_ffi.LIBRARY_ENV] = previous
        self.assertEqual(caught.exception.code, LIBRARY_NOT_FOUND)

    def test_library_without_the_abi_is_rejected(self):
        # pythonapi is a real shared library that exports no cortex_engine_*.
        with self.assertRaises(CortexError) as caught:
            CortexEngine(library=ctypes.pythonapi)
        self.assertEqual(caught.exception.error_code, "CORTEX_FFI_LIBRARY_INCOMPATIBLE")


class PackagingTests(unittest.TestCase):
    def test_pyproject_version_matches_package(self):
        text = (REPO_ROOT / "python" / "pyproject.toml").read_text(encoding="utf-8")
        match = re.search(r'^version = "([^"]+)"', text, re.MULTILINE)
        self.assertIsNotNone(match, "pyproject.toml has no version")
        self.assertEqual(match.group(1), cortex_ffi.__version__)

    def test_public_names_are_exported(self):
        for name in cortex_ffi.__all__:
            self.assertTrue(hasattr(cortex_ffi, name), "missing export %s" % name)


if __name__ == "__main__":
    unittest.main()
