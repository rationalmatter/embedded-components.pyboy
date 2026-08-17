#
# License: See LICENSE.md file
# GitHub: https://github.com/Baekalfen/PyBoy
#
"""Guards for the C-varargs logging interface.

``pyboy/logging/logging.pxd`` declares the logging methods as C varargs
(``cpdef void debug(self, str, ...) noexcept with gil``) so that they remain
callable from ``nogil`` code. A C varargs slot cannot carry a Python object,
which has two consequences this module pins:

1. **No call site may feed a ``%s`` slot.** The compiler rejects passing a
   Python object as a varargs parameter, but the diagnostic depends on the
   argument's inferred type: a compile-time string literal is instead coerced
   to ``char *`` and passed silently, and ``logging.pyx`` would read it back as
   a ``PyObject *``. That failure has no build-time diagnostic at all, so a
   source-level assertion is the only thing that catches it. It also only shows
   up at run time when the log level actually reaches the call, which is why
   the runtime half of this module logs at ``DEBUG``.

2. **A conversion in the *message text* must not read a slot.** Log messages
   routinely carry file paths, symbol-file lines and cartridge titles — data
   that can contain a percent sign. ``%s`` is therefore not a supported
   conversion at all, so no such text can make the reader dereference a slot
   the caller never passed.
"""

import ast
import os
import re
import subprocess
import sys

import pytest

PYBOY_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pyboy")

LEVELS = {"critical", "error", "warning", "info", "debug"}

# The conversion set logging.pyx reads back out of the varargs. Kept in sync
# with `VARARG_CONVERSIONS` there; `test_only_scalar_conversions_are_varargs`
# asserts they agree.
SCALAR_CONVERSIONS = "xdf"
ANY_CONVERSION = re.compile(r"%[0-9.]*([a-zA-Z])")


def _iter_logger_calls():
    """Yield (path, ast.Call) for every ``logger.<level>(...)`` in pyboy/."""
    for dirpath, _dirs, files in os.walk(PYBOY_DIR):
        if "__pycache__" in dirpath:
            continue
        for name in sorted(files):
            if not name.endswith((".py", ".pyx", ".pxi")):
                continue
            path = os.path.join(dirpath, name)
            with open(path, encoding="utf-8") as handle:
                source = handle.read()
            try:
                tree = ast.parse(source, filename=path)
            except SyntaxError:
                # Cython-only syntax; logging.pyx defines the logger and does
                # not call it.
                continue
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in LEVELS and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "logger"
                ):
                    yield path, node


def test_the_scan_finds_the_logging_call_sites():
    """A guard on the guard: an ast walk that silently matches nothing would
    make every assertion below vacuous."""
    assert len(list(_iter_logger_calls())) > 50


def test_no_call_site_passes_a_string_through_a_varargs_slot():
    offenders = []
    for path, node in _iter_logger_calls():
        varargs = node.args[1:]
        if not varargs:
            continue
        fmt = node.args[0]
        if not (isinstance(fmt, ast.Constant) and isinstance(fmt.value, str)):
            offenders.append(f"{path}:{node.lineno}: varargs with a non-literal format string")
            continue
        for conversion in ANY_CONVERSION.findall(fmt.value):
            if conversion not in SCALAR_CONVERSIONS:
                offenders.append(f"{path}:{node.lineno}: '%{conversion}' is not a scalar varargs conversion")
    assert not offenders, "\n".join(offenders)


def test_the_number_of_varargs_matches_the_format_string():
    offenders = []
    for path, node in _iter_logger_calls():
        fmt = node.args[0]
        if not (isinstance(fmt, ast.Constant) and isinstance(fmt.value, str)):
            continue
        expected = len(ANY_CONVERSION.findall(fmt.value))
        if expected != len(node.args) - 1:
            offenders.append(
                f"{path}:{node.lineno}: {expected} conversion(s), {len(node.args) - 1} argument(s)"
            )
    assert not offenders, "\n".join(offenders)


def test_the_build_does_not_suppress_the_compilers_varargs_diagnostic():
    """The other half of the guard, and the half that covers what a source scan
    cannot: a scalar conversion (``%x``) whose argument happens to be a Python
    object is caught by the compiler, not by reading format strings. The build
    used to monkeypatch that diagnostic away, which is how two such call sites
    survived. Nothing may put it back."""
    setup_py = os.path.join(os.path.dirname(PYBOY_DIR), "setup.py")
    with open(setup_py, encoding="utf-8") as handle:
        source = handle.read()
    tree = ast.parse(source, filename=setup_py)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                assert not (
                    isinstance(target, ast.Attribute) and target.attr == "error"
                    and isinstance(target.value, ast.Name) and target.value.id == "Errors"
                ), "setup.py reassigns Cython's Errors.error"


def test_only_scalar_conversions_are_varargs():
    """Pin the reader's conversion set, so the source scan above and the
    implementation cannot drift apart."""
    with open(os.path.join(PYBOY_DIR, "logging", "logging.pyx"), encoding="utf-8") as handle:
        source = handle.read()
    match = re.search(r"^cdef str VARARG_CONVERSIONS = '([a-z]+)'$", source, re.M)
    assert match, "VARARG_CONVERSIONS not found in logging.pyx"
    assert match.group(1) == SCALAR_CONVERSIONS
    assert "s" not in match.group(1)


# The runtime half runs in a subprocess: a regression here is a segmentation
# fault, which would take the whole test session down rather than fail one test.
_PROBE = """
import sys
from pyboy.logging import get_logger, log_level

log_level("DEBUG")
logger = get_logger("probe")


def deep(depth, pad):
    if depth:
        return deep(depth - 1, pad)
    logger.error("rom%s.gb: percent-s in the message text")
    logger.error("rom%d.gb: percent-d in the message text")
    logger.error("100%% done")
    logger.debug("plain message")


for i in range(0, 40, 7):
    deep(i, "x" * (i * 13))
sys.stdout.write("PROBE OK\\n")
"""


def test_a_conversion_in_the_message_text_reads_no_slot():
    """A file path, symbol-file line or cartridge title may contain a percent
    sign; logging one must not read a varargs slot that was never passed."""
    result = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True)
    assert result.returncode == 0, f"exit {result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "PROBE OK" in result.stdout
    # The text is logged as written, not consumed as a conversion.
    assert "rom%s.gb" in result.stdout


_DEBUG_BOOT = """
import sys
from pyboy import PyBoy

pyboy = PyBoy(sys.argv[1], window="null", log_level="DEBUG")
pyboy.tick(10, False)
pyboy.stop(save=False)
sys.stdout.write("BOOT OK\\n")
"""


def test_booting_at_debug_log_level(default_rom):
    """The `%s` slots that had no compile-time diagnostic were all on DEBUG
    paths, so the default log level never reached them: a build carrying the
    defect boots and ticks perfectly until someone asks for debug logs."""
    result = subprocess.run(
        [sys.executable, "-c", _DEBUG_BOOT, default_rom], capture_output=True, text=True
    )
    assert result.returncode == 0, f"exit {result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "BOOT OK" in result.stdout


if __name__ == "__main__":
    pytest.main([__file__])
