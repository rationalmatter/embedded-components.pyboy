#
# License: See LICENSE.md file
# GitHub: https://github.com/Baekalfen/PyBoy
#
"""Save-state round trips against the bundled ROM.

The adversarial module next door checks that a CORRUPT state cannot admit a
value the live path could not produce. This one checks the other half: that a
state written by a real run restores to the same emulator, and that the
normalisation the adversarial fixes introduced did not quietly change what a
legitimate state means. Every mask and modulo added there is meant to be a
no-op on a value the live path wrote, and a round trip that reproduces the
emulator bit for bit is what makes that claim testable rather than asserted.
"""

import hashlib
import io

import pytest

from pyboy import PyBoy


def _boot(rom, frames, **kwargs):
    pyboy = PyBoy(rom, window="null", **kwargs)
    for _ in range(frames):
        pyboy.tick(1, True, kwargs.get("sound_emulated", False))
    return pyboy


def _memory_digest(pyboy):
    """Fingerprint of the whole 64 KB address space.

    Sensitive to the CPU, PPU, timer, MBC and boot ROM all agreeing, so any
    residue from a bad restore moves it.
    """
    return hashlib.sha256(bytes(pyboy.memory[0x0000:0x10000])).hexdigest()


@pytest.mark.parametrize("frames", [1, 17, 60])
def test_state_restores_the_emulator_exactly(default_rom, frames):
    pyboy = _boot(default_rom, frames)
    blob = io.BytesIO()
    pyboy.save_state(blob)
    saved = _memory_digest(pyboy)

    # Move the emulator away from the saved point, then come back to it.
    for _ in range(11):
        pyboy.tick(1, True, False)
    diverged = _memory_digest(pyboy)
    assert diverged != saved, "ticking did not change memory; the probe cannot discriminate"

    blob.seek(0)
    pyboy.load_state(blob)
    assert _memory_digest(pyboy) == saved, "restore did not reproduce the saved emulator"
    pyboy.stop(save=False)


def test_state_round_trip_is_byte_stable(default_rom):
    """save -> load -> save must reproduce the blob, not merely a working emulator."""
    pyboy = _boot(default_rom, 23)
    first = io.BytesIO()
    pyboy.save_state(first)

    first.seek(0)
    pyboy.load_state(first)
    second = io.BytesIO()
    pyboy.save_state(second)

    assert second.getvalue() == first.getvalue(), "a state did not survive its own round trip"
    pyboy.stop(save=False)


def test_restored_emulator_continues_identically(default_rom):
    """Two emulators at the same point must stay together as they run on."""
    reference = _boot(default_rom, 30)
    blob = io.BytesIO()
    reference.save_state(blob)

    restored = PyBoy(default_rom, window="null")
    blob.seek(0)
    restored.load_state(blob)

    for step in range(40):
        reference.tick(1, True, False)
        restored.tick(1, True, False)
        assert _memory_digest(restored) == _memory_digest(reference), (
            "restored emulator diverged %d frames after the restore" % (step + 1)
        )
    reference.stop(save=False)
    restored.stop(save=False)


def test_state_round_trip_with_sound_enabled(default_rom):
    """The sound section carries the fields the adversarial module normalises."""
    pyboy = _boot(default_rom, 12, sound_emulated=True)
    first = io.BytesIO()
    pyboy.save_state(first)
    first.seek(0)
    pyboy.load_state(first)
    second = io.BytesIO()
    pyboy.save_state(second)
    assert second.getvalue() == first.getvalue()

    # And the emulator is still usable afterwards.
    pyboy.tick(1, True, True)
    assert pyboy.sound.ndarray.shape[1] == 2
    pyboy.stop(save=False)
