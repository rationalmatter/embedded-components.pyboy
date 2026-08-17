#
# License: See LICENSE.md file
# GitHub: https://github.com/Baekalfen/PyBoy
#
"""Fixtures for the offline suite.

This directory is deliberately NOT under ``tests/``. Both ``pyboy/conftest.py``
and ``tests/conftest.py`` reach for inputs this suite must never need: encrypted
commercial ROMs fetched over the network, a writable working directory, a git
executable, and a display backend. ``pyboy/conftest.py`` in particular declares
an ``autouse`` fixture depending on those ROMs, so every test in any directory
below it skips when they are absent -- including tests that take no fixtures at
all. Sitting outside that subtree is what keeps this suite runnable.

Everything here resolves from the INSTALLED package (``pyboy.__file__``) rather
than from the repository layout, so the suite runs unchanged against a checkout,
against a wheel installed into a virtualenv, and against a cross-compiled build
deployed next to its interpreter.
"""

import os

import pytest

import pyboy


@pytest.fixture(scope="session")
def package_dir():
    """Directory of the imported pyboy package, wherever it was installed."""
    return os.path.dirname(os.path.abspath(pyboy.__file__))


@pytest.fixture(scope="session")
def default_rom(package_dir):
    """PyBoy's own bundled ROM.

    A first-party asset that ships inside the package, so it is available
    wherever the package is -- unlike every other ROM the suite could ask for.
    """
    rom = os.path.join(package_dir, "default_rom.gb")
    if not os.path.isfile(rom):
        pytest.fail(f"the bundled default ROM is missing from the installed package ({rom})")
    return rom
