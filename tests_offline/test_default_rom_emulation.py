#
# License: See LICENSE.md file
# GitHub: https://github.com/Baekalfen/PyBoy
#
"""Deterministic emulation of the bundled ROM.

The emulator is integer logic with no clock, no randomness and no host
dependency, so the same ROM ticked the same number of times must produce the
same bytes on every build and every platform. That makes a digest ladder the
cheapest broad regression check available: it fingerprints the CPU, PPU, timer,
MBC and boot ROM all agreeing at once, and a change in any of them moves it.

The expected values are recorded rather than derived, which only means something
if the probe can tell states apart -- so the ladder asserts the three digests are
mutually distinct before comparing them to the recorded ones. A probe that
returned a constant would satisfy every equality check and detect nothing.

⚠️ TWO PARTS OF THE CALL ARE PART OF THE MEASUREMENT, and both were found the
hard way -- each produces a plausible-looking ladder of three mutually distinct
digests that simply is not the recorded one:

* ``tick(n)`` is not ``tick(1)`` n times. Ticking to the checkpoint in one call
  and ticking to it one frame at a time give different memory. A fresh emulator
  ticked straight to a checkpoint and one ticked incrementally THROUGH the
  earlier checkpoints do agree, so the ladder may reuse an emulator -- but each
  advance has to go into a single call.
* ``sound_emulated`` defaults to ON, and the APU registers live inside the 64 KB
  address space this digests. Passing ``sound_emulated=False`` therefore changes
  the digest even with no sound consumed. The recorded values are the default,
  i.e. the sound engine running; nothing here may construct the emulator with
  sound explicitly disabled.
"""

import hashlib

import pytest

from pyboy import PyBoy
from pyboy.api.constants import COLS, ROWS

# sha256 of the full 64 KB address space after N ticks of the bundled ROM.
MEMORY_DIGESTS = {
    17: "f81d174cee1bdccc25762a2bdbedced2c5e8621070f42de112f1847b617ae656",
    120: "18f3c50595982d4c59d8b9a2b15ac8182229fe0c0f1cfe170b4754f075ba8912",
    600: "7d5fa1db32668ec82abdd73c0ce1f3f1cebe313b60895a20672b0ac485cff383",
}

DEFAULT_ROM_SHA256 = "d2c2627aa7167d58e5e0b0072d9173714de146821f43a9f45102dded191987f9"
DEFAULT_ROM_SIZE = 32768
SAMPLE_RATE = 48000


def _ticked(rom, count, sound=False, render=False):
    # sound_emulated is deliberately left at its default -- see the module
    # docstring; passing it explicitly moves every digest below.
    pyboy = PyBoy(rom, window="null")
    pyboy.tick(count, render, sound)
    return pyboy


def _memory_digest(pyboy):
    return hashlib.sha256(bytes(pyboy.memory[0x0000:0x10000])).hexdigest()


def test_the_bundled_rom_is_the_expected_bytes(default_rom):
    with open(default_rom, "rb") as handle:
        data = handle.read()
    assert len(data) == DEFAULT_ROM_SIZE
    assert hashlib.sha256(data).hexdigest() == DEFAULT_ROM_SHA256


def test_the_digest_ladder_discriminates(default_rom):
    """Guard against a probe that cannot tell two emulator states apart."""
    digests = {ticks: _memory_digest(_ticked(default_rom, ticks)) for ticks in MEMORY_DIGESTS}
    assert len(set(digests.values())) == len(digests), (
        "the memory digests are not mutually distinct, so the ladder proves nothing: %r" % digests
    )


@pytest.mark.parametrize("ticks", sorted(MEMORY_DIGESTS))
def test_memory_digest_ladder(default_rom, ticks):
    pyboy = _ticked(default_rom, ticks)
    assert _memory_digest(pyboy) == MEMORY_DIGESTS[ticks], (
        "emulation diverged from the recorded result at %d ticks" % ticks
    )
    pyboy.stop(save=False)


def test_framebuffer_is_wellformed_and_stable(default_rom):
    pyboy = _ticked(default_rom, 120, render=True)
    frame = pyboy.screen.ndarray
    assert frame.shape == (ROWS, COLS, 4)
    assert frame.dtype.name == "uint8"
    assert frame.flags["C_CONTIGUOUS"]

    first = hashlib.sha256(frame.tobytes()).hexdigest()
    again = hashlib.sha256(_ticked(default_rom, 120, render=True).screen.ndarray.tobytes()).hexdigest()
    assert first == again, "the same ROM ticked the same number of times produced a different frame"

    colours = {tuple(pixel) for row in frame for pixel in row}
    assert len(colours) > 1, "the frame is a single flat colour; nothing was rendered"
    pyboy.stop(save=False)


def test_a_button_press_changes_the_emulation(default_rom):
    """Without this, every digest above could be pinning a frozen emulator."""
    idle = _ticked(default_rom, 60)
    idle_digest = _memory_digest(idle)
    idle.stop(save=False)

    pressed = _ticked(default_rom, 60)
    pressed.button("a")
    pressed.tick(10, False, False)
    assert _memory_digest(pressed) != idle_digest, "input did not reach the emulator"
    pressed.stop(save=False)


def test_sound_buffer_shape_matches_the_sample_rate(default_rom):
    """One row per stereo frame, and one frame's worth of rows per tick.

    `audiobuffer_head` counts samples in the flat buffer while the ndarray is
    shaped in rows of two, so trimming rows with the flat head returned the whole
    allocation -- including the row of headroom the frame never wrote. At 48 kHz
    that is 801 rows 60 times a second into a 48000 Hz sink.
    """
    pyboy = _ticked(default_rom, 20, sound=True)
    assert pyboy.sound.sample_rate == SAMPLE_RATE
    rows, channels = pyboy.sound.ndarray.shape
    assert channels == 2
    assert rows == pyboy.sound.raw_buffer_head // 2, (
        "the sound ndarray reports %d rows for a head of %d samples" % (rows, pyboy.sound.raw_buffer_head)
    )
    assert rows <= SAMPLE_RATE // 60, (
        "a single frame produced %d rows, more than the %d a second of wall clock allows"
        % (rows, SAMPLE_RATE // 60)
    )
    pyboy.stop(save=False)
