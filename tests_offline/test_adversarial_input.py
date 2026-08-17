#
# License: See LICENSE.md file
# GitHub: https://github.com/Baekalfen/PyBoy
#
"""Adversarial-input regression tests.

A ROM file and a save state are both untrusted input: they come from wherever the
user got the game. Every value a state file restores is written straight into an
emulator field, and many of those fields are used as raw array indices in code
compiled with bounds checking disabled. The governing rule these tests encode is:

    *a restore may not admit any value that the live path cannot produce.*

Stated precisely, because the difference matters when reading the assertions. A
restored value is folded with the SAME bound the live assignment sites use, and
that bound is computed from the same cartridge or hardware metadata they use --
so the fold is a no-op on everything a real run writes. Where one field is shared
by several cartridge controllers, the bound is the widest of them: the ROM bank
is folded modulo the banks on the cartridge, the RAM bank modulo the RAM banks on
it, plus the clock-register window when the cartridge carries a clock. A restore
can therefore still name a bank that the PARTICULAR controller in use would never
select -- a controller that only ever selects bank 0 will accept a restored bank 2
on a four-bank cartridge -- but never a cell outside the allocation, never a cell
whose read and write sides disagree, and never a value that reaches a piece of
hardware the cartridge does not have.

Each test corrupts one field of an otherwise perfectly valid, correctly sized,
correct-version state file and asserts that the emulator folds it back into the
range normal emulation can reach. The corruption never changes the file length or
the state version, so neither of those checks can catch it.

The tests deliberately avoid ticking the emulator with a hostile value in place:
on an unpatched build some of these values cause an unrecoverable loop or an
out-of-bounds access, which would take the whole test session down instead of
producing a failure. Asserting on a save -> corrupt -> load -> save round trip
gives the same coverage with a clean failure.
"""

import io

import pytest

from pyboy import PyBoy
from pyboy.api.constants import COLS, ROWS
from pyboy.utils import PyBoyException, STATE_VERSION

# Hardware sizes. These are duplicated here rather than imported because the
# corresponding module-level constants become C statics once the emulator is
# compiled and are no longer reachable from Python.
BANK_SIZE = 16 * 1024
RAM_BANK_SIZE = 8 * 1024
ALLOCATED_RAM_BANKS = 16
VIDEO_RAM = 8 * 1024
OBJECT_ATTRIBUTE_MEMORY = 0xA0
LINES_PER_FRAME = 154  # ROWS visible scanlines plus 10 of VBLANK
FRAME_CYCLES = 70224  # cycles in one full frame, all 154 lines
CGB_NUM_PALETTES = 8
PALETTE_ENTRIES = CGB_NUM_PALETTES * 4
INTERNAL_RAM0 = 8 * 1024
INTERNAL_RAM0_CGB = INTERNAL_RAM0 * 4
NON_IO_INTERNAL_RAM0 = 0x60
IO_PORTS = 0x4C
INTERNAL_RAM1 = 0x7F
NON_IO_INTERNAL_RAM1 = 0x34
WAVETABLE_FRAMES = 8
WAVE_FRAMES = 32
MAX_VOLUME_SHIFT = 4

NINTENDO_LOGO = bytes([
    0xCE, 0xED, 0x66, 0x66, 0xCC, 0x0D, 0x00, 0x0B, 0x03, 0x73, 0x00, 0x83, 0x00, 0x0C, 0x00, 0x0D,
    0x00, 0x08, 0x11, 0x1F, 0x88, 0x89, 0x00, 0x0E, 0xDC, 0xCC, 0x6E, 0xE6, 0xDD, 0xDD, 0xD9, 0x99,
    0xBB, 0xBB, 0x67, 0x63, 0x6E, 0x0E, 0xEC, 0xCC, 0xDD, 0xDC, 0x99, 0x9F, 0xBB, 0xB9, 0x33, 0x3E,
])


def build_rom(banks=2, carttype=0x00, ram_size_code=0x02, cgb_flag=0x00, filler=0x00):
    """A header-valid cartridge image with a body of `filler` bytes."""
    data = bytearray([filler]) * (BANK_SIZE * banks)
    data[0x100:0x104] = bytes([0x00, 0xC3, 0x50, 0x01])  # NOP; JP 0x0150
    data[0x104:0x134] = NINTENDO_LOGO
    data[0x134:0x13F] = b"TESTROM".ljust(11, b"\0")
    data[0x13F:0x143] = b"\0\0\0\0"
    data[0x143] = cgb_flag
    data[0x144:0x147] = b"\0\0\0"
    data[0x147] = carttype
    data[0x148] = max(0, (banks * BANK_SIZE).bit_length() - 15)
    data[0x149] = ram_size_code
    data[0x14A] = 0x01
    data[0x14B] = 0x33
    data[0x14C] = 0x00
    data[0x150:0x152] = bytes([0x18, 0xFE])  # JR -2
    checksum = 0
    for address in range(0x134, 0x14D):
        checksum = (checksum - data[address] - 1) & 0xFF
    data[0x14D] = checksum
    return bytes(data)


def boot(rom_bytes, frames=3, **kwargs):
    pyboy = PyBoy(io.BytesIO(rom_bytes), window="null", **kwargs)
    for _ in range(frames):
        pyboy.tick(1, False, kwargs.get("sound_emulated", False))
    return pyboy


def save_state(pyboy):
    buffer = io.BytesIO()
    pyboy.save_state(buffer)
    return bytearray(buffer.getvalue())


def load_state(pyboy, blob):
    pyboy.load_state(io.BytesIO(bytes(blob)))


def read_u64(blob, offset):
    return int.from_bytes(bytes(blob[offset:offset + 8]), "little")


def write_u64(blob, offset, value):
    blob[offset:offset + 8] = int(value).to_bytes(8, "little")


class StateLayout:
    """Byte offsets of individual fields inside a save state.

    Derived from the order in which save_state() writes them. `verify()` re-reads a
    few fields whose live values are known and fails loudly if the layout has drifted,
    so a change to the state format shows up as a layout error rather than as a test
    that silently checks the wrong byte.
    """

    def __init__(self, pyboy, cgb, external_ram_count, samples_per_frame=800):
        self.cgb = cgb
        self.external_ram_count = external_ram_count
        offset = 5  # state version, bootrom_enabled, key1, double_speed, cgb
        if cgb:
            offset += 10  # hdma
        self.cpu = offset
        offset += 26

        self.lcd = offset
        self.vram0 = offset
        offset += VIDEO_RAM
        self.oam = offset
        offset += OBJECT_ATTRIBUTE_MEMORY
        self.lcdc = offset
        offset += 4  # LCDC, BGP, OBP0, OBP1
        self.stat = offset
        offset += 1
        self.ly = offset
        self.lyc = offset + 1
        offset += 2
        offset += 4  # SCY, SCX, WY, WX
        self.scanline_parameters = offset
        offset += ROWS * 5
        offset += 5  # cgb, speed_shift, frame_done, first_frame, reset
        offset += 24  # last_cycles, clock, clock_target
        self.next_stat_mode = offset
        offset += 1
        if cgb:
            offset += VIDEO_RAM  # VRAM1
            offset += 1  # vbk
            self.background_palette_index = offset + 2  # value, auto_inc, *index*, hl
            offset += 4
            offset += PALETTE_ENTRIES * 2  # background palette memory
            self.object_palette_index = offset + 2
            offset += 4
            offset += PALETTE_ENTRIES * 2

        self.sound = offset
        self.audio_buffer_head = offset
        offset += 8
        self.samples_per_frame = offset
        offset += 8
        self.cycles_per_sample = offset
        offset += 8
        self.audio_buffer = offset
        self.audio_buffer_length = (samples_per_frame + 1) * 2
        offset += self.audio_buffer_length
        offset += 1  # speed_shift
        offset += 24  # cycles_target, cycles_target_512Hz, _cycles_to_interrupt
        offset += 16  # cycles, last_cycles
        offset += 16  # div_apu_counter, div_apu
        offset += 2  # poweron, disable_sampling
        offset += 8  # per-channel left/right routing
        offset += 1  # NR50
        self.sweep_channel = offset
        offset += 77
        self.tone_channel = offset
        self.tone_duty_cycle = offset
        self.tone_period = offset + 33
        self.tone_wave_frame = offset + 41
        offset += 57
        self.wave_channel = offset
        self.wave_period = offset + 39
        self.wave_frame = offset + 47
        self.wave_volume_shift = offset + 55
        offset += 63
        self.noise_channel = offset
        offset += 65

        self.renderer = offset
        offset += ROWS * COLS * 5
        self.ram = offset
        offset += (INTERNAL_RAM0_CGB if cgb else INTERNAL_RAM0)
        offset += NON_IO_INTERNAL_RAM0 + IO_PORTS + INTERNAL_RAM1 + NON_IO_INTERNAL_RAM1
        self.timer = offset
        offset += 24

        self.cartridge = offset
        self.rom_bank_selected = offset
        self.ram_bank_selected = offset + 1
        self.ram_bank_enabled = offset + 2
        self.memory_model = offset + 3
        self.cartridge_ram = offset + 4

    def verify(self, pyboy, blob):
        assert blob[0] == STATE_VERSION, "unexpected state version"
        assert blob[self.ly] == pyboy.memory[0xFF44], "layout drift: scanline counter"
        assert blob[self.stat] == pyboy.memory[0xFF41], "layout drift: LCD status register"
        assert read_u64(blob, self.samples_per_frame) == 800, "layout drift: sound section"
        assert blob[self.next_stat_mode] <= 3, "layout drift: next LCD mode"
        return self


# --------------------------------------------------------------------- ROM files


def test_single_bank_rom_mirrors_bank_zero():
    """A 16 KiB image has no bank 1, so the switchable window must mirror bank 0.

    The bank register is initialised to 1 before the game has written anything, and
    that value is used directly as the first index into the ROM bank array.
    """
    rom = build_rom(banks=1, carttype=0x01, ram_size_code=0x00, filler=0xA5)
    pyboy = boot(rom)
    window = bytes(pyboy.memory[0x4000:0x8000])
    assert len(window) == BANK_SIZE
    # Everything outside the 0x100-0x14F header area of bank 0 is the filler byte.
    assert set(window[0x200:]) == {0xA5}, "switchable ROM window is not backed by cartridge data"
    pyboy.stop(save=False)


def test_invalid_ram_size_code_is_reported():
    """An unknown RAM-size byte in the header must produce a normal load failure."""
    rom = build_rom(banks=2, carttype=0x03, ram_size_code=0x7F)
    with pytest.raises(PyBoyException):
        boot(rom)


def test_ram_size_code_lookup_does_not_leak_key_error():
    rom = build_rom(banks=2, carttype=0x03, ram_size_code=0x7F)
    with pytest.raises(Exception) as excinfo:
        boot(rom)
    assert not isinstance(excinfo.value, KeyError), "header parsing leaked a raw KeyError"


# ----------------------------------------------------------- cartridge bank state


def test_corrupt_ram_bank_index_is_normalised_on_load():
    rom = build_rom(banks=2, carttype=0x09, ram_size_code=0x04)  # 16 RAM banks
    pyboy = boot(rom)
    layout = StateLayout(pyboy, cgb=False, external_ram_count=16).verify(pyboy, save_state(pyboy))

    blob = save_state(pyboy)
    original_length = len(blob)
    blob[layout.ram_bank_selected] = 200
    load_state(pyboy, blob)

    restored = save_state(pyboy)
    assert len(restored) == original_length, "the corruption must not change the file length"
    assert restored[layout.ram_bank_selected] < ALLOCATED_RAM_BANKS, (
        "RAM bank index %d survived a state load; it is used as a raw index into a "
        "%d-bank buffer" % (restored[layout.ram_bank_selected], ALLOCATED_RAM_BANKS)
    )
    pyboy.stop(save=False)


def test_corrupt_ram_bank_index_cannot_write_outside_the_ram_banks():
    """The whole RAM allocation is serialised, so every legal write must show up in it."""
    marker = 0x5A
    rom = build_rom(banks=2, carttype=0x09, ram_size_code=0x04)
    pyboy = boot(rom)
    layout = StateLayout(pyboy, cgb=False, external_ram_count=16)

    blob = save_state(pyboy)
    blob[layout.ram_bank_selected] = 200
    blob[layout.ram_bank_enabled] = 1
    load_state(pyboy, blob)

    for offset in range(0x2000):
        pyboy.memory[0xA000 + offset] = marker

    after = save_state(pyboy)
    written = after[layout.cartridge_ram:layout.cartridge_ram + ALLOCATED_RAM_BANKS * RAM_BANK_SIZE]
    assert written.count(marker) == 0x2000, (
        "only %d of 8192 cartridge-RAM writes landed inside the RAM banks" % written.count(marker)
    )
    pyboy.stop(save=False)


def test_the_ram_bank_index_names_the_same_bank_to_read_and_to_write():
    """Read and write must fold an out-of-range bank index the same way.

    The bank register is masked at every use rather than once at assignment, so
    the read side and the write side each carry their own modulo. If those two
    bounds differ, a restored index that is legal for neither picks a different
    cell on the way in than on the way out: the byte is written to one bank and
    read back from another, and cartridge RAM silently stops holding what was
    stored in it. Both bounds are memory-safe on their own, which is exactly why
    a divergence is invisible without this test.
    """
    marker = 0x3C
    rom = build_rom(banks=2, carttype=0x09, ram_size_code=0x03)  # 4 RAM banks
    pyboy = boot(rom)
    layout = StateLayout(pyboy, cgb=False, external_ram_count=4)

    blob = save_state(pyboy)
    blob[layout.ram_bank_selected] = 200
    blob[layout.ram_bank_enabled] = 1
    load_state(pyboy, blob)

    pyboy.memory[0xA000] = marker
    assert pyboy.memory[0xA000] == marker, (
        "a cartridge RAM byte written at 0xA000 read back as 0x%02X; the read and the "
        "write disagree about which bank the restored index names" % pyboy.memory[0xA000]
    )
    pyboy.stop(save=False)


def test_an_rtc_register_cannot_be_selected_on_a_cartridge_without_a_clock():
    """The RTC register window is only reachable when there is an RTC to reach.

    MBC3 maps values 0x08-0x0C of the RAM bank register onto the clock registers
    instead of onto a RAM bank. Cartridge types 0x11, 0x12 and 0x13 are MBC3
    WITHOUT a clock, so the RTC object is None -- and the field is typed, so the
    call through it is compiled as a direct dereference with no None check. A
    state file that restores a value inside that window therefore has to be
    folded out of it, on any cartridge whose clock is absent.
    """
    rom = build_rom(banks=2, carttype=0x13, ram_size_code=0x03)  # MBC3+RAM+BATTERY
    pyboy = boot(rom)
    layout = StateLayout(pyboy, cgb=False, external_ram_count=4)

    blob = save_state(pyboy)
    blob[layout.ram_bank_selected] = 0x0A  # an RTC register on a clock-bearing MBC3
    load_state(pyboy, blob)

    restored = save_state(pyboy)
    assert restored[layout.ram_bank_selected] < 4, (
        "RAM bank index 0x%02X survived a state load on an MBC3 cartridge with no "
        "clock; the write path routes it to a None RTC"
        % restored[layout.ram_bank_selected]
    )
    pyboy.stop(save=False)


def test_a_cartridge_without_a_clock_survives_a_write_through_the_rtc_window():
    """The same defect reached from the live path rather than from a state file.

    ⚠️ On a build without the fix this test FAULTS rather than failing: the RTC
    register write is compiled to a call through a null pointer inside a
    ``noexcept nogil`` function, so there is nothing to raise and nothing to
    catch. A ROM is enough on its own -- no state file is involved.
    """
    rom = build_rom(banks=2, carttype=0x13, ram_size_code=0x03)
    pyboy = boot(rom)

    pyboy.memory[0x4000] = 0x08  # RAM bank register -> RTC register select
    pyboy.memory[0x0000] = 0x0A  # enable cartridge RAM
    pyboy.memory[0xA000] = 0x42  # routed to the clock on a cartridge that has none

    layout = StateLayout(pyboy, cgb=False, external_ram_count=4)
    assert save_state(pyboy)[layout.ram_bank_selected] < 4, (
        "the live path selected an RTC register on a cartridge with no clock"
    )
    pyboy.stop(save=False)


def test_corrupt_rom_bank_index_is_normalised_on_load():
    rom = build_rom(banks=2, carttype=0x01, ram_size_code=0x00)
    pyboy = boot(rom)
    layout = StateLayout(pyboy, cgb=False, external_ram_count=1)

    blob = save_state(pyboy)
    blob[layout.rom_bank_selected] = 200
    load_state(pyboy, blob)

    restored = save_state(pyboy)
    assert restored[layout.rom_bank_selected] < 2, (
        "ROM bank index %d survived a state load on a 2-bank cartridge"
        % restored[layout.rom_bank_selected]
    )
    pyboy.stop(save=False)


# ------------------------------------------------------------------- LCD state


def test_corrupt_scanline_counter_is_normalised_on_load():
    """LY indexes the per-scanline parameter table and the screen buffer."""
    rom = build_rom(banks=2, carttype=0x01, ram_size_code=0x00)
    pyboy = boot(rom)
    layout = StateLayout(pyboy, cgb=False, external_ram_count=1).verify(pyboy, save_state(pyboy))

    blob = save_state(pyboy)
    blob[layout.ly] = 250
    load_state(pyboy, blob)

    assert pyboy.memory[0xFF44] < LINES_PER_FRAME, (
        "scanline counter %d survived a state load; hardware counts 0-%d"
        % (pyboy.memory[0xFF44], LINES_PER_FRAME - 1)
    )
    pyboy.stop(save=False)


def test_corrupt_lcd_mode_is_normalised_on_load():
    """Only modes 0-3 exist; a wider value has no matching branch in the state machine."""
    rom = build_rom(banks=2, carttype=0x01, ram_size_code=0x00)
    pyboy = boot(rom)
    layout = StateLayout(pyboy, cgb=False, external_ram_count=1).verify(pyboy, save_state(pyboy))

    blob = save_state(pyboy)
    blob[layout.next_stat_mode] = 250
    load_state(pyboy, blob)

    restored = save_state(pyboy)
    assert restored[layout.next_stat_mode] <= 3, (
        "next LCD mode %d survived a state load" % restored[layout.next_stat_mode]
    )
    pyboy.stop(save=False)


def _enter_hblank_at(pyboy, layout, ly):
    """Load a state whose LCD is one transition away from HBLANK on line `ly`."""
    blob = save_state(pyboy)
    blob[layout.ly] = ly
    blob[layout.stat] = 0x83  # mode 3, so the next transition is into HBLANK
    blob[layout.next_stat_mode] = 0
    blob[layout.lcdc] = 0x91  # LCD and background on
    load_state(pyboy, blob)


@pytest.mark.parametrize("ly", list(range(ROWS, LINES_PER_FRAME)))
def test_no_scanline_is_drawn_above_the_visible_rows(ly):
    """Nothing may be rendered on a line that has no row in the buffers.

    Lines 144-153 are VBLANK: every one of them is a LEGAL value of the scanline
    counter, so folding a restored counter into the hardware range does not stop
    this -- the render guard does. The live state machine only enters mode 0 with
    a counter below the visible row count, but a state file can pair any counter
    with any mode, and the HBLANK branch then indexes a uint8_t[144][5] table and
    the screen buffer with it. Neither is bounds-checked once compiled.

    NOTE ON THE FAILURE MODE. Unlike every other case in this module, this one
    cannot be asserted from a distance: the write lands in whatever follows the
    table, and on a build without the guard the outcome ranges from silently
    corrupting the LCD's own clock bookkeeping (line 144, measured) to a
    segmentation fault (line 148, measured). So this test does not assert on a
    round trip -- it drives the case and requires the emulator to survive it and
    still produce a serialisable state. On a regressed build it takes the process
    down instead of reporting a failure, and that IS the signal; there is no
    in-process way to catch a write to memory the array never owned. The
    complementary detector is the instrumented build, where the same corpus runs
    against an extension compiled with trapping array-bounds checks.
    """
    rom = build_rom(banks=2, carttype=0x01, ram_size_code=0x00)
    pyboy = boot(rom)
    layout = StateLayout(pyboy, cgb=False, external_ram_count=1)

    _enter_hblank_at(pyboy, layout, ly)
    pyboy.tick(1, True, False)

    assert pyboy.screen.ndarray.shape == (ROWS, COLS, 4)
    assert len(save_state(pyboy)) == len(save_state(pyboy)), "state size became unstable"
    assert pyboy.memory[0xFF44] < LINES_PER_FRAME
    pyboy.stop(save=False)


def test_a_scanline_above_the_visible_rows_leaves_the_lcd_clock_intact():
    """The first line past the visible rows overwrites the field next to the table.

    The per-scanline parameter table is a uint8_t[144][5] C array member, and the
    LCD's cycle bookkeeping is laid out immediately after it. Writing row 144
    therefore lands on that bookkeeping rather than outside the object, which
    makes this the one line in the VBLANK range whose corruption is visible from
    Python: the emulator keeps running, with a clock it never computed.

    Asserted against line 143 -- the last legal row, whose write is in bounds --
    rather than against a recorded number, so the check survives a change to the
    emulator's timing.
    """
    rom = build_rom(banks=2, carttype=0x01, ram_size_code=0x00)
    reference = {}
    for ly in (ROWS - 1, ROWS):
        pyboy = boot(rom)
        layout = StateLayout(pyboy, cgb=False, external_ram_count=1)
        _enter_hblank_at(pyboy, layout, ly)
        pyboy.tick(1, True, False)
        blob = save_state(pyboy)
        base = layout.scanline_parameters + ROWS * 5 + 5  # past cgb/speed/frame flags
        reference[ly] = read_u64(blob, base + 8)  # the LCD's cycle counter
        pyboy.stop(save=False)

    in_bounds, one_past = reference[ROWS - 1], reference[ROWS]
    assert abs(one_past - in_bounds) < FRAME_CYCLES // 2, (
        "the LCD cycle counter is %d after rendering line %d but %d after line %d; a "
        "write to the row past the parameter table landed on it"
        % (one_past, ROWS, in_bounds, ROWS - 1)
    )


# --------------------------------------------------------------- CGB palettes


def test_corrupt_palette_index_is_normalised_on_load():
    """The palette index selects one of 32 colour entries in a fixed-size array."""
    rom = build_rom(banks=2, carttype=0x1B, ram_size_code=0x02, cgb_flag=0x80)
    pyboy = boot(rom, cgb=True)
    layout = StateLayout(pyboy, cgb=True, external_ram_count=1).verify(pyboy, save_state(pyboy))

    blob = save_state(pyboy)
    blob[layout.background_palette_index] = 250
    blob[layout.object_palette_index] = 250
    load_state(pyboy, blob)

    restored = save_state(pyboy)
    limit = PALETTE_ENTRIES
    assert restored[layout.background_palette_index] < limit, (
        "background palette index %d survived a state load; the array holds %d entries"
        % (restored[layout.background_palette_index], limit)
    )
    assert restored[layout.object_palette_index] < limit
    pyboy.stop(save=False)


# ------------------------------------------------------------------ sound state


def test_corrupt_wave_frame_is_normalised_on_load():
    """The wave-channel frame counter indexes a 16-byte sample memory as frame // 2."""
    rom = build_rom(banks=2, carttype=0x01, ram_size_code=0x00)
    pyboy = boot(rom, sound_emulated=True)
    layout = StateLayout(pyboy, cgb=False, external_ram_count=1).verify(pyboy, save_state(pyboy))

    blob = save_state(pyboy)
    write_u64(blob, layout.wave_frame, 1 << 40)
    load_state(pyboy, blob)

    restored = save_state(pyboy)
    assert read_u64(restored, layout.wave_frame) < WAVE_FRAMES, (
        "wave frame %d survived a state load" % read_u64(restored, layout.wave_frame)
    )
    pyboy.stop(save=False)


def test_corrupt_duty_cycle_index_is_normalised_on_load():
    """The duty-cycle selector indexes a 4 x 8 wave table."""
    rom = build_rom(banks=2, carttype=0x01, ram_size_code=0x00)
    pyboy = boot(rom, sound_emulated=True)
    layout = StateLayout(pyboy, cgb=False, external_ram_count=1)

    blob = save_state(pyboy)
    blob[layout.tone_duty_cycle] = 255
    write_u64(blob, layout.tone_wave_frame, 1 << 40)
    load_state(pyboy, blob)

    restored = save_state(pyboy)
    assert restored[layout.tone_duty_cycle] < 4, (
        "duty-cycle index %d survived a state load" % restored[layout.tone_duty_cycle]
    )
    assert read_u64(restored, layout.tone_wave_frame) < WAVETABLE_FRAMES
    pyboy.stop(save=False)


@pytest.mark.parametrize("field", ["tone_period", "wave_period"])
def test_non_positive_channel_period_is_repaired_on_load(field):
    """A channel period drives a loop that only terminates for a positive value."""
    rom = build_rom(banks=2, carttype=0x01, ram_size_code=0x00)
    pyboy = boot(rom, sound_emulated=True)
    layout = StateLayout(pyboy, cgb=False, external_ram_count=1)
    offset = getattr(layout, field)

    blob = save_state(pyboy)
    write_u64(blob, offset, 0)
    load_state(pyboy, blob)

    restored = save_state(pyboy)
    period = read_u64(restored, offset)
    assert 0 < period < (1 << 63), "%s is %d after a state load" % (field, period)
    pyboy.stop(save=False)


def test_corrupt_audio_buffer_head_is_normalised_on_load():
    """Each sample writes a stereo pair, so an odd head writes past the buffer end."""
    rom = build_rom(banks=2, carttype=0x01, ram_size_code=0x00)
    pyboy = boot(rom, sound_emulated=True)
    layout = StateLayout(pyboy, cgb=False, external_ram_count=1).verify(pyboy, save_state(pyboy))

    blob = save_state(pyboy)
    write_u64(blob, layout.audio_buffer_head, layout.audio_buffer_length - 1)
    load_state(pyboy, blob)

    head = read_u64(save_state(pyboy), layout.audio_buffer_head)
    assert head % 2 == 0, "audio buffer head %d is odd after a state load" % head
    assert head + 1 < layout.audio_buffer_length
    pyboy.stop(save=False)


def test_corrupt_volume_shift_is_normalised_on_load():
    """The volume shift is applied to a 4-bit sample; hardware never exceeds 4."""
    rom = build_rom(banks=2, carttype=0x01, ram_size_code=0x00)
    pyboy = boot(rom, sound_emulated=True)
    layout = StateLayout(pyboy, cgb=False, external_ram_count=1)

    blob = save_state(pyboy)
    write_u64(blob, layout.wave_volume_shift, 4000)
    load_state(pyboy, blob)

    shift = read_u64(save_state(pyboy), layout.wave_volume_shift)
    assert shift <= MAX_VOLUME_SHIFT, "volume shift %d survived a state load" % shift
    pyboy.stop(save=False)
