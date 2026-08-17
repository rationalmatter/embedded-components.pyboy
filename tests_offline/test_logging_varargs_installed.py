#
# License: See LICENSE.md file
# GitHub: https://github.com/Baekalfen/PyBoy
#
"""The C-varargs logging guard, checked against the INSTALLED package.

``tests/test_logging_varargs.py`` is the full guard, and it is the one to read
for why this class of defect exists. It cannot run everywhere this suite has
to: it resolves the sources through the repository layout, it reads ``setup.py``
to assert the compiler diagnostic is still armed, and it isolates its two
runtime cases in a subprocess. None of the three is available on a platform
that ships the package without its build tree and cannot spawn an interpreter.

This module keeps the half that travels: the source scan, run against whatever
``pyboy`` the test session actually imported, plus the runtime check for a
conversion appearing in message TEXT. The source files are shipped alongside the
compiled modules, so the scan reads exactly the sources the binaries were built
from.

The logger is declared C varargs so it stays callable from ``nogil`` code, which
means a Python object handed to a ``%s`` slot is read back with ``va_arg`` and
dereferenced. Two things have to hold: no call site may feed a non-scalar
conversion, and no message TEXT may contain a conversion the caller did not pass
an argument for.
"""

import ast
import os
import re

import pytest

LEVELS = {"critical", "error", "warning", "info", "debug"}

# The conversion set the logger reads back out of the varargs. '%s' is
# deliberately absent: it was the only conversion that dereferenced.
SCALAR_CONVERSIONS = "xdf"
ANY_CONVERSION = re.compile(r"%[0-9.]*([a-zA-Z])")


def _iter_logger_calls(package_dir):
    """Yield (path, ast.Call) for every ``logger.<level>(...)`` in the package."""
    for dirpath, _dirs, files in os.walk(package_dir):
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
                continue  # Cython-only syntax; those files do not call the logger
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in LEVELS and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "logger"
                ):
                    yield path, node


def test_the_scan_finds_the_logging_call_sites(package_dir):
    """A guard on the guard: a scan that silently matches nothing would make
    every assertion below vacuous, and this one walks an installed tree whose
    layout is not the repository's."""
    found = len(list(_iter_logger_calls(package_dir)))
    assert found > 50, f"the scan matched only {found} call sites in {package_dir}"


def test_no_call_site_passes_a_string_through_a_varargs_slot(package_dir):
    offenders = []
    for path, node in _iter_logger_calls(package_dir):
        varargs = node.args[1:]
        if not varargs:
            continue
        fmt = node.args[0]
        if not (isinstance(fmt, ast.Constant) and isinstance(fmt.value, str)):
            offenders.append(f"{path}:{node.lineno}: varargs with a non-literal format string")
            continue
        for conversion in ANY_CONVERSION.findall(fmt.value):
            if conversion not in SCALAR_CONVERSIONS:
                offenders.append(
                    f"{path}:{node.lineno}: '%{conversion}' is not a scalar varargs conversion")
    assert not offenders, "\n".join(offenders)


def test_the_number_of_varargs_matches_the_format_string(package_dir):
    offenders = []
    for path, node in _iter_logger_calls(package_dir):
        fmt = node.args[0]
        if not (isinstance(fmt, ast.Constant) and isinstance(fmt.value, str)):
            continue
        expected = len(ANY_CONVERSION.findall(fmt.value))
        if expected != len(node.args) - 1:
            offenders.append(
                f"{path}:{node.lineno}: {expected} conversion(s), {len(node.args) - 1} argument(s)")
    assert not offenders, "\n".join(offenders)


@pytest.mark.parametrize("text", ["percent %s in text", "percent %d in text", "100%% done"])
def test_a_conversion_in_the_message_text_reads_no_slot(text):
    """A message whose TEXT carries a conversion must be logged, not parsed.

    The first argument is always the format string, and log messages carry file
    paths, symbol-file lines and cartridge titles -- all user-supplied. Reading a
    slot the caller never passed dereferences whatever was on the stack; a ROM
    named ``rom%s.gb`` was enough to fault a build whose reader still accepted
    '%s'.
    """
    from pyboy.logging import get_logger, log_level

    log_level("DEBUG")
    try:
        logger = get_logger("offline-guard")
        logger.debug(text)
        logger.info(text)
        logger.warning(text)
    finally:
        log_level("WARNING")


def test_a_rom_name_carrying_a_conversion_can_be_loaded(default_rom, tmp_path):
    """The end-to-end shape of the same defect: the file name reaches a log
    message as its format string."""
    from pyboy import PyBoy
    from pyboy.logging import log_level

    hostile = tmp_path / "rom%s%d.gb"
    with open(default_rom, "rb") as src, open(hostile, "wb") as dst:
        dst.write(src.read())

    log_level("DEBUG")
    try:
        pyboy = PyBoy(str(hostile), window="null")
        for _ in range(3):
            pyboy.tick(1, True, False)
        pyboy.stop(save=False)
    finally:
        log_level("WARNING")
