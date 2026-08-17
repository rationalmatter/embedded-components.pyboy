#
# License: See LICENSE.md file
# GitHub: https://github.com/Baekalfen/PyBoy
#

import array

import pyboy
from pyboy.utils import IntIOWrapper, PyBoyException, PyBoyInvalidInputException

from .rtc import RTC

logger = pyboy.logging.get_logger(__name__)

# Number of 8KB cartridge RAM banks we allocate. The largest cartridge RAM size in
# the wild is 128KB, and allocating the maximum unconditionally keeps the Cython
# code simple. Every index into `rambanks` has to stay below this.
RAM_BANKS = 16

# MBC3 maps values 0x08-0x0C of the RAM bank register to the RTC registers instead
# of to a RAM bank. Only a cartridge that HAS a clock produces them: on an MBC3
# without one the field holding the clock is empty, and the field is typed, so a
# call through it is a bare dereference with no check in front of it.
RTC_REGISTER_FIRST = 0x08
RTC_REGISTER_LAST = 0x0C


class BaseMBC:
    def __init__(self, rombanks, ram_file, rtc_file, external_ram_count, carttype, sram, battery, rtc_enabled):
        self.rombanks = rombanks
        self.carttype = carttype

        self.battery = battery
        self.rtc_enabled = rtc_enabled

        if self.rtc_enabled:
            self.rtc = RTC(rtc_file)
        else:
            self.rtc = None

        self.rambank_initialized = False
        self.external_rom_count = len(rombanks)
        # Every RAM bank index is taken modulo this, and the result indexes an
        # allocation of RAM_BANKS banks. The bound therefore has to hold for the
        # modulo to mean anything; it comes from a table in this package rather
        # than from the cartridge, so this is a guard on future edits to that
        # table, not on the header.
        if not 1 <= external_ram_count <= RAM_BANKS:
            raise PyBoyException(
                "Cartridge RAM bank count %d is outside the allocated %d banks"
                % (external_ram_count, RAM_BANKS)
            )
        self.external_ram_count = external_ram_count
        self.init_rambanks(external_ram_count)

        # CGB flag overlaps with earlier game titles
        self.cgb = bool(self.rombanks[0, 0x0143] >> 7)
        self.gamename = self.getgamename(rombanks)

        self.memorymodel = 0
        self.rambank_enabled = False
        self.rambank_selected = 0
        # A cartridge with a single 16KB bank has no bank 1: the hardware mirrors
        # bank 0 into the switchable window. Without the modulo, the initial value
        # indexes one bank past the end of `rombanks` until the game happens to
        # write a bank-select register.
        self.rombank_selected = 1 % self.external_rom_count
        self.rombank_selected_low = 0

        if ram_file is not None and self.battery:
            self.load_ram(IntIOWrapper(ram_file))
        else:
            logger.debug("No RAM file found. Skipping.")

    def stop(self, ram_file, rtc_file):
        if ram_file is not None and self.battery:
            self.save_ram(IntIOWrapper(ram_file))

        if self.rtc_enabled:
            self.rtc.stop(rtc_file)

    def save_state(self, f):
        f.write(self.rombank_selected)
        f.write(self.rambank_selected)
        f.write(self.rambank_enabled)
        f.write(self.memorymodel)
        self.save_ram(f)
        if self.rtc_enabled:
            self.rtc.save_state(f)

    def load_state(self, f, state_version):
        # A state file is untrusted input. Both bank registers are used directly as
        # array indices, so a restored value has to be brought back into the range
        # the live path can produce. Each mask below is the SAME bound the live
        # assignment sites apply, computed from the same cartridge metadata, so it
        # is a no-op for every value a real run can write; the ROM one also matches
        # how the hardware wraps a bank select modulo the banks actually present.
        self.rombank_selected = f.read() % self.external_rom_count
        rambank_selected = f.read()
        if self.rtc_enabled and RTC_REGISTER_FIRST <= rambank_selected <= RTC_REGISTER_LAST:
            # The clock registers. Only a cartridge carrying a clock can select
            # them, and only such a cartridge has one to read them from -- so they
            # must survive a round trip here and must NOT be admitted anywhere
            # else, where the write path would call through an empty field.
            self.rambank_selected = rambank_selected
        else:
            self.rambank_selected = rambank_selected % self.external_ram_count
        self.rambank_enabled = f.read()
        self.memorymodel = f.read()
        self.load_ram(f)
        if self.rtc_enabled:
            self.rtc.load_state(f, state_version)

    def save_ram(self, f):
        if not self.rambank_initialized:
            logger.warning("Saving RAM is not supported on %0.2x", self.carttype)
            return 0

        for bank in range(self.external_ram_count):
            for byte in range(8 * 1024):
                f.write(self.rambanks[bank, byte])

        logger.debug("RAM saved.")

    def load_ram(self, f):
        if not self.rambank_initialized:
            logger.warning("Loading RAM is not supported on %0.2x", self.carttype)
            return 0

        for bank in range(self.external_ram_count):
            for byte in range(8 * 1024):
                self.rambanks[bank, byte] = f.read()

        logger.debug("RAM loaded.")

    def init_rambanks(self, n):
        self.rambank_initialized = True
        # In real life the values in RAM are scrambled on initialization.
        # Allocating the maximum, as it is easier in Cython. And it's just 128KB...
        self.rambanks = memoryview(array.array("B", [0] * (8 * 1024 * RAM_BANKS))).cast(
            "B", shape=(RAM_BANKS, 8 * 1024)
        )

    def getgamename(self, rombanks):
        # Title was originally 0x134-0x143.
        # Later 0x13F-0x142 became manufacturer code and 0x143 became a CGB flag
        if self.cgb:
            end = 0x0142  # Including manufacturer code
            # end = 0x013F # Excluding potential(?) manufacturer code
        else:
            end = 0x0143
        return "".join([chr(rombanks[0, x]) for x in range(0x0134, end)]).split("\0")[0]

    def setitem(self, address, value):
        raise PyBoyException("Cannot set item in MBC")

    def overrideitem(self, rom_bank, address, value):
        if 0x0000 <= address < 0x4000:
            logger.debug(
                "Performing overwrite on address: 0x%04x:0x%04x. New value: 0x%04x Old value: 0x%04x",
                rom_bank,
                address,
                value,
                self.rombanks[rom_bank, address],
            )
            self.rombanks[rom_bank, address] = value
        else:
            raise PyBoyInvalidInputException("Invalid override address: %0.4x", address)

    def getitem(self, address):
        if 0xA000 <= address < 0xC000:
            # if not self.rambank_initialized:
            #     logger.error("RAM banks not initialized: 0.4x", address)

            if not self.rambank_enabled:
                return 0xFF

            if self.rtc_enabled and RTC_REGISTER_FIRST <= self.rambank_selected <= RTC_REGISTER_LAST:
                return self.rtc.getregister(self.rambank_selected)
            else:
                # Defence in depth: the assignment sites already keep this below
                # the bank count, but this is a raw index into the RAM allocation.
                # It must be the SAME modulus the write side uses, or an index the
                # assignment sites did not produce names one bank on the way in and
                # another on the way out.
                return self.rambanks[self.rambank_selected % self.external_ram_count, address - 0xA000]
        # else:
        #     logger.error("Reading address invalid: %0.4x", address)

    def __repr__(self):
        return "\n".join(
            [
                "MBC class: %s" % self.__class__.__name__,
                "Game name: %s" % self.gamename,
                "GB Color: %s" % str(self.rombanks[0, 0x143] == 0x80),
                "Cartridge type: %s" % hex(self.carttype),
                "Number of ROM banks: %s" % self.external_rom_count,
                "Active ROM bank: %s" % self.rombank_selected,
                # "Memory bank type: %s" % self.ROMBankController,
                "Number of RAM banks: %s" % len(self.rambanks),
                "Active RAM bank: %s" % self.rambank_selected,
                "Battery: %s" % self.battery,
                "RTC: %s" % self.rtc_enabled,
            ]
        )


class ROMOnly(BaseMBC):
    def setitem(self, address, value):
        if 0x2000 <= address < 0x4000:
            if value == 0:
                value = 1
            self.rombank_selected = (value & 0b1) % self.external_rom_count
            logger.debug("Switching bank 0x%0.4x, 0x%0.2x", address, value)
        elif 0xA000 <= address < 0xC000:
            self.rambanks[self.rambank_selected % self.external_ram_count, address - 0xA000] = value
        # else:
        #     logger.debug("Unexpected write to 0x%0.4x, value: 0x%0.2x", address, value)
