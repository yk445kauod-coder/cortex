#!/usr/bin/env bash
# Builds the Cortex C ABI and runs the Python ctypes tests against it.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"

python=${PYTHON:-}
if [ -z "$python" ]; then
  for candidate in python3 python; do
    if command -v "$candidate" >/dev/null 2>&1; then
      python=$candidate
      break
    fi
  done
fi
if [ -z "$python" ]; then
  echo "ffi-python: no Python interpreter found, skipping the ctypes tests." >&2
  echo "ffi-python: install Python 3.9 or newer (apt install python3, brew install python," >&2
  echo "ffi-python: or https://www.python.org/downloads/) and rerun this script." >&2
  exit 0
fi

echo "ffi-python: building cortex-ffi"
cargo build -p cortex-ffi

target=${CARGO_TARGET_DIR:-target}
case "$(uname -s)" in
  Darwin) names="libcortex_ffi.dylib" ;;
  MINGW*|MSYS*|CYGWIN*) names="cortex_ffi.dll" ;;
  *) names="libcortex_ffi.so" ;;
esac

library="$target/debug/$names"
if [ ! -f "$library" ]; then
  echo "ffi-python: expected $library after the build" >&2
  exit 1
fi
library="$(cd "$(dirname "$library")" && pwd)/$(basename "$library")"

echo "ffi-python: running the ctypes tests against $library"
CORTEX_FFI_LIBRARY="$library" \
PYTHONPATH="$root/python${PYTHONPATH:+:$PYTHONPATH}" \
  "$python" -m unittest discover -s python/tests -v
