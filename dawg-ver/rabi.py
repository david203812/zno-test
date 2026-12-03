"""
Rabi Oscillation on a real RFSoC4x2 board.

Sequence: Laser ON (Init) -> dark -> MW (pulse length swept) -> dark -> Laser ON (Read)

The MW frequency is fixed and the MW pulse length is swept. The tProc loops
the waveform `reps` times so the Laser PMOD and MW DAC outputs can be probed
with an oscilloscope. No ADC data is analyzed.

Prerequisites
-------------
1. The QICK Pyro4 server must be running on the board via jupyter notebook. See README.
2. Define the board parameters in `.env` and load it before running
   (python-dotenv does it automatically; otherwise `set -a; source .env; set +a`).
3. Verify MW_CHANNEL / ADC_CHANNEL / LASER_PMOD in `.env` match your wiring.
"""

from copy import copy
import matplotlib.pyplot as plt

# board_setup must be imported first: it loads .env
from board_setup import (
    DAC_OFFSET_NS,
    T_INIT_NS,
    T_DARK_NS,
    T_READ_NS,
    connect_board,
    ns_to_treg,
    build_default_config,
)

from qick.averager_program import QickSweep
from qickdawg.nvpulsing.nvaverageprogram import NVAveragerProgram

# ==============================================================================
# 0. Connect to the board
# ==============================================================================
soc, soccfg = connect_board()


# ==============================================================================
# 1. Rabi program
# ==============================================================================
class Rabi(NVAveragerProgram):
    """
    Fixed MW frequency, swept MW pulse length.

    Parameters (required cfg attributes)
    -------------------------------------------------------------------
    adc_channel, laser_gate_pmod, mw_channel, mw_nqz, mw_gain, reps
                       -- same as PulsedODMR
    mw_fMHz            -- fixed MW frequency
    nsweep_points      -- number of pulse-length sweep points
    init_treg          -- Init laser pulse width (register units)
    dark_pre_treg      -- gap between end of Init and start of MW
    mw_treg_start      -- MW pulse length sweep start
    mw_treg_stop       -- MW pulse length sweep stop (also used as the fixed window width)
    dark_post_treg     -- gap between end of MW window and start of Read
    read_treg          -- Read laser pulse width / ADC integration window
    relax_delay_treg   -- delay between reps
    """

    required_cfg = [
        "adc_channel",
        "laser_gate_pmod",
        "mw_channel",
        "mw_nqz",
        "mw_gain",
        "mw_fMHz",
        "nsweep_points",
        "reps",
        "init_treg",
        "dark_pre_treg",
        "mw_treg_start",
        "mw_treg_stop",
        "dark_post_treg",
        "read_treg",
        "relax_delay_treg",
    ]

    def initialize(self):
        self.check_cfg()

        if self.cfg.mw_gain > 30000:
            assert 0, "Microwave gain exceeds maximum value"

        self.cfg.readout_integration_treg = self.cfg.read_treg
        self.setup_readout()

        self.declare_gen(ch=self.cfg.mw_channel, nqz=self.cfg.mw_nqz)

        self.set_pulse_registers(
            ch=self.cfg.mw_channel,
            style="const",
            freq=self.cfg.mw_freg,
            gain=self.cfg.mw_gain,
            length=self.cfg.mw_treg_start,
            phase=0,
        )

        # The hardware generator has no separate "length" register: the pulse
        # length is packed into the low 16 bits of the "mode" register
        # (see qick.asm_v1.get_mode_code()). Sweep "mode" directly; the flag
        # bits in the high bits are unaffected as long as the sweep does not
        # overflow 16 bits.
        # self.mw_length_register = self.get_gen_reg(self.cfg.mw_channel, "mode")

        mgr = self._gen_mgrs[self.cfg.mw_channel]

        start_val = mgr.get_mode_code(
            phrst=None,
            stdysel=None,
            mode=None,
            outsel="dds",
            length=self.cfg.mw_treg_start,
        )
        stop_val = mgr.get_mode_code(
            phrst=None,
            stdysel=None,
            mode=None,
            outsel="dds",
            length=self.cfg.mw_treg_stop,
        )

        self.mw_length_register = self.get_gen_reg(self.cfg.mw_channel, "mode")
        print(start_val)

        self.add_sweep(
            QickSweep(
                self,
                self.mw_length_register,
                start_val,
                stop_val,
                self.cfg.nsweep_points,
            )
        )

        self.synci(100)
        if (self.cfg.ddr4 is True) or (self.cfg.mr is True):
            self.trigger(ddr4=self.cfg.ddr4, mr=self.cfg.mr, adc_trig_offset=0)
        self.synci(100)

    def body(self):
        # Init: laser ON
        self.trigger(
            pins=[self.cfg.laser_gate_pmod],
            width=self.cfg.init_treg,
            adc_trig_offset=0,
            t=0,
        )

        # MW pulse (laser is off); length is swept by QickSweep
        t_mw = self.cfg.init_treg + self.cfg.dark_pre_treg
        self.pulse(ch=self.cfg.mw_channel, t=t_mw - ns_to_treg(DAC_OFFSET_NS))

        # Read: start time is computed from the maximum MW length, so every
        # rep has the same total duration regardless of the current sweep step
        t_read = t_mw + self.cfg.mw_treg_stop + self.cfg.dark_post_treg
        self.trigger(
            adcs=self.cfg.adcs,
            pins=[self.cfg.laser_gate_pmod],
            width=self.cfg.read_treg,
            adc_trig_offset=0,
            t=t_read,
        )

        self.wait_all()
        self.sync_all(self.cfg.relax_delay_treg)

    def acquire(self, raw_data=False, *arg, **kwarg):
        return super().acquire(readouts_per_experiment=1, *arg, **kwarg)


# ==============================================================================
# 2. Configuration
# ==============================================================================
# The RFSoC4x2 DAC usually cannot reach 8.2 GHz. If the MW frequency is out of
# range, freq2reg raises a RuntimeError listing the allowed range
# [-f_dds/2, f_dds/2]. In that case lower the frequency, e.g.:
#   MW_FIXED_FMHZ = soccfg['gens'][MW_CHANNEL]['f_dds'] / 2 - guard
# (board wiring: MW_CHANNEL / ADC_CHANNEL / LASER_PMOD / MW_NQZ come from .env)

RABI_FREQ_MAX_MHZ = 36.2
T_PI_NS = 1.0 / (2 * RABI_FREQ_MAX_MHZ) * 1000.0  # ~13.8 ns

MW_FMHZ_PAPER = 300.0  # lower this if the hardware range is exceeded (see above)

MW_PULSE_SCAN_MAX_NS = 130.0
N_SWEEP_POINTS = 50

default_config = build_default_config(
    reps=10000
)  # waveform loops (for oscilloscope observation)

config = copy(default_config)
config.mw_fMHz = MW_FMHZ_PAPER
config.mw_treg_start = ns_to_treg(1.0)  # ~0, avoids a zero-length pulse
config.mw_treg_stop = ns_to_treg(
    MW_PULSE_SCAN_MAX_NS
)  # sweep end and fixed window width
config.nsweep_points = config.nsweep_points = (
    config.mw_treg_stop - config.mw_treg_start
) + 1

print(
    f"Rabi sweep: MW pulse width {1.0:.1f} - {MW_PULSE_SCAN_MAX_NS:.1f} ns "
    f"({config.mw_treg_start} - {config.mw_treg_stop} ticks), {N_SWEEP_POINTS} points"
)
print(
    f"Reference tπ for compilation = {T_PI_NS:.2f} ns (max Rabi frequency ΩR/2π={RABI_FREQ_MAX_MHZ}MHz)"
)
print(
    f"Assumed Init/Read laser pulse width = {T_INIT_NS:.0f} ns -> {config.init_treg} ticks, "
    f"assumed dark gap = {T_DARK_NS:.0f} ns -> {config.dark_post_treg} ticks"
)

prog = Rabi(config)

print(
    "\n=== tProcessor assembly compiled successfully (Rabi: Init-MW(sweep length)-Read, real hardware) ==="
)
print(prog.asm())


# ==============================================================================
# 3. Play the waveform on the board (for oscilloscope probing, no ADC analysis)
# ==============================================================================
# Probe the Laser PMOD TTL output (LASER_PMOD) and the MW DAC output (MW_CHANNEL).
print(
    f"\n[Running] Looping Rabi waveform on the board ({config.reps} loops), "
    f"probe the Laser PMOD / MW DAC outputs with an oscilloscope ..."
)
prog.acquire(soc, progress=True)
print("[Done] Waveform playback finished.")


# ==============================================================================
# 4. Plot the pulse sequence sent to the board
# ==============================================================================
try:
    fig_dac = prog.plot_pulses()
    plt.suptitle(
        "QICK DAC Pulse Synthesis (Rabi: Init-MW(sweep length)-Read, real board)"
    )
    plt.show()
except Exception as e:
    print(f"Skipped DAC waveform plotting: {e}")
