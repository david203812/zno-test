"""
Ramsey Interferometry on a real RFSoC4x2 board.

Sequence: repeat [Readout (laser ON) -> dark_pre -> pi/2 -> free evolution tau (swept)
                  -> pi/2 -> dark_post]
          (loops directly back to Readout; no separate Init or inter-rep relax delay)

The tProc loops the waveform `reps` times so the Laser PMOD and MW DAC outputs
can be probed with an oscilloscope. No ADC data is analyzed.

Prerequisites
-------------
1. The QICK Pyro4 server must be running on the board via jupyter notebook. See README.
2. Define the board parameters in `.env` and load it before running
   (python-dotenv does it automatically; otherwise `set -a; source .env; set +a`).
3. Verify MW_CHANNEL / ADC_CHANNEL / LASER_PMOD in `.env` match your wiring.
"""

import matplotlib.pyplot as plt
from copy import copy
from utils import format_duration_ns, plot_pulse_sequence, run_with_scale, treg_to_ns

# board_setup must be imported first: it loads .env
from board_setup import (
    DAC_OFFSET_NS,
    T_DARK_NS,
    T_READ_NS,
    connect_board,
    ns_to_offset,
    ns_to_treg,
    build_default_config,
)

from qick.averager_program import QickSweep
from qickdawg.nvpulsing.nvaverageprogram import NVAveragerProgram

# ==============================================================================
# 0. Parameters & Sequence Class
# ==============================================================================


# ==============================================================================
# 1. Ramseyprogram
# ==============================================================================
class Ramsey(NVAveragerProgram):
    """
    Fixed (detuned) MW frequency, swept free-evolution time tau.

    Parameters (required cfg attributes)
    -------------------------------------------------------------------
    adc_channel, laser_gate_pmod, mw_channel, mw_nqz, mw_gain, reps
                       -- same as PulsedODMR
    mw_fMHz            -- MW frequency (transition center plus a fixed detuning)
    mw_pi2_treg        -- pi/2 pulse width (register units)
    delay_start_treg   -- tau sweep start
    delay_end_treg     -- tau sweep end
    nsweep_points      -- number of tau sweep points
    dark_pre_treg      -- gap between end of Readout and first pi/2
    dark_post_treg     -- gap between end of second pi/2 and next Readout
    read_treg          -- Read laser pulse width / ADC integration window
    """

    required_cfg = [
        "adc_channel",
        "laser_gate_pmod",
        "mw_channel",
        "mw_nqz",
        "mw_gain",
        "mw_fMHz",
        "mw_pi2_treg",
        "delay_start_treg",
        "delay_end_treg",
        "nsweep_points",
        "reps",
        "dark_pre_treg",
        "dark_post_treg",
        "read_treg",
    ]

    def initialize(self):
        self.check_cfg()

        if self.cfg.mw_gain > 30000:
            assert 0, "Microwave gain exceeds maximum value"

        self.cfg.readout_integration_treg = self.cfg.read_treg
        self.setup_readout()

        self.declare_gen(ch=self.cfg.mw_channel, nqz=self.cfg.mw_nqz)

        # pi/2 pulse: fixed frequency, length and gain; phase 0
        self.set_pulse_registers(
            ch=self.cfg.mw_channel,
            style="const",
            freq=self.cfg.mw_freg,
            gain=self.cfg.mw_gain,
            length=self.cfg.mw_pi2_treg,
            phase=0,
        )

        # tau is a separate register that is linearly swept; body() adds it to
        # the tProc time pointer via sync().
        self.delay_register = self.new_gen_reg(
            self.cfg.mw_channel, name="delay", init_val=self.cfg.delay_start_treg
        )

        self.add_sweep(
            QickSweep(
                self,
                self.delay_register,
                self.cfg.delay_start_treg,
                self.cfg.delay_end_treg,
                self.cfg.nsweep_points,
            )
        )

        self.synci(100)
        if (self.cfg.ddr4 is True) or (self.cfg.mr is True):
            self.trigger(ddr4=self.cfg.ddr4, mr=self.cfg.mr, adc_trig_offset=0)
        self.synci(100)

        self.mw_offset_treg = ns_to_offset(DAC_OFFSET_NS)
        self.mw_gap_treg = self.cfg.dark_pre_treg - self.mw_offset_treg
        if self.mw_gap_treg < 0:
            raise ValueError(
                "dark_pre_treg must be >= DAC_OFFSET_NS converted to tProc ticks; "
                "increase T_DARK_NS or reduce DAC_OFFSET_NS."
            )

    def body(self):
        # 1. Readout (also acts as Init for upcoming sequence): laser ON + ADC trigger
        self.trigger(
            adcs=self.cfg.adcs,
            pins=[self.cfg.laser_gate_pmod],
            width=self.cfg.read_treg,
            adc_trig_offset=0,
            t=0,
        )
        self.wait_all()
        self.sync_all(self.mw_gap_treg)

        # 2. First pi/2 pulse (scheduled mw_offset_treg early to compensate DAC latency)
        self.pulse(ch=self.cfg.mw_channel, t=0)
        self.sync_all()

        # 3. Free evolution: MW off, wait for the swept tau
        self.sync(self.delay_register.page, self.delay_register.addr)
        self.sync_all()

        # 4. Second pi/2 pulse (t=0 plays at the pointer advanced by sync())
        self.pulse(ch=self.cfg.mw_channel, t=0)

        # 5. dark_post gap (plus DAC offset) before looping directly back to Readout
        self.sync_all(self.cfg.dark_post_treg + self.mw_offset_treg)

    def acquire(self, raw_data=False, *arg, **kwarg):
        return super().acquire(readouts_per_experiment=1, *arg, **kwarg)

    def plot_pulses(self):
        """Plot the Ramsey pulse sequence with configured tau sweep parameters."""
        read_ns = treg_to_ns(self, self.cfg.read_treg)
        dark_pre_ns = treg_to_ns(self, self.cfg.dark_pre_treg)
        pi2_ns = treg_to_ns(self, self.cfg.mw_pi2_treg)
        tau_start_ns = treg_to_ns(self, self.cfg.delay_start_treg)
        tau_end_ns = treg_to_ns(self, self.cfg.delay_end_treg)
        dark_post_ns = treg_to_ns(self, self.cfg.dark_post_treg)
        offset_ns = treg_to_ns(self, getattr(self, "mw_offset_treg", 0))

        if self.cfg.delay_start_treg == self.cfg.delay_end_treg:
            tau_dur = format_duration_ns(tau_start_ns)
            sweep_note = f"Fixed free-evolution time tau = {tau_dur} (debug mode)"
        else:
            tau_dur = f"{format_duration_ns(tau_start_ns)} ~ {format_duration_ns(tau_end_ns)}"
            sweep_note = (
                f"Sweep free-evolution time tau from {format_duration_ns(tau_start_ns)} to "
                f"{format_duration_ns(tau_end_ns)} in {self.cfg.nsweep_points} steps"
            )

        blocks = [
            {
                "label": "Read / Init",
                "duration": format_duration_ns(read_ns),
                "width": 1.8,
                "laser": True,
                "adc": True,
            },
            {
                "label": "dark_pre",
                "duration": format_duration_ns(dark_pre_ns),
                "width": 0.9,
            },
            {
                "label": "pi/2",
                "mw_label": "pi/2 (0 deg)",
                "duration": format_duration_ns(pi2_ns),
                "width": 1.0,
                "mw": True,
            },
            {
                "label": "tau (free evol.)",
                "duration": tau_dur,
                "width": 1.7,
                "sweep": self.cfg.delay_start_treg != self.cfg.delay_end_treg,
            },
            {
                "label": "pi/2",
                "mw_label": "pi/2 (0 deg)",
                "duration": format_duration_ns(pi2_ns),
                "width": 1.0,
                "mw": True,
            },
            {
                "label": "dark_post",
                "duration": format_duration_ns(dark_post_ns),
                "width": 0.9,
            },
        ]
        return plot_pulse_sequence(
            blocks,
            title="Ramsey Interferometry Pulse Sequence (loop: Readout -> MW)",
            sweep_note=sweep_note,
            reps=self.cfg.reps,
            mw_fMHz=self.cfg.mw_fMHz,
            footer_note=f"Loops directly back to Readout (no relax delay); DAC offset = {offset_ns:.1f} ns",
        )


# ==============================================================================
# 2. Configuration
# ==============================================================================
# The RFSoC4x2 DAC usually cannot reach 8.2 GHz. If the MW frequency is out of
# range, freq2reg raises a RuntimeError. In that case lower the frequency, e.g.:
#   MW_FIXED_FMHZ = soccfg['gens'][MW_CHANNEL]['f_dds'] / 2 - guard
# (board wiring: MW_CHANNEL / ADC_CHANNEL / LASER_PMOD / MW_NQZ come from .env)

T_PI_NS = 13.8
T_PI2_NS = T_PI_NS / 2.0  # ~6.9 ns

MW_CENTER_FMHZ_PAPER = (
    300.0  # transition center placeholder; lower if the hardware range is exceeded
)
RAMSEY_DETUNING_MHZ = 60.0  # fixed detuning (expected oscillation frequency)
MW_FMHZ_PAPER = MW_CENTER_FMHZ_PAPER + RAMSEY_DETUNING_MHZ

DELAY_SCAN_MAX_NS = 70.0
N_SWEEP_POINTS = 60

# Oscilloscope debug switch.
# The loop order is reps (outer) -> tau (inner), so a scope sees all tau values
# overlaid. Set DEBUG_FIX_TAU_NS to a number to hold tau fixed and compare the
# Read pulse position between runs with different values. Set to None for the
# normal tau sweep.
DEBUG_FIX_TAU_NS = None


def main():
    soc, _ = connect_board()

    default_config = build_default_config(
        reps=1
    )  # waveform loops (for oscilloscope observation)

    config = copy(default_config)
    config.mw_fMHz = MW_FMHZ_PAPER
    config.mw_pi2_treg = ns_to_treg(T_PI2_NS)

    if DEBUG_FIX_TAU_NS is not None:
        # Fixed tau: nsweep_points=2 is the minimum QickSweep allows; with
        # start == stop both points use the same delay.
        config.nsweep_points = 2
        _fixed_treg = ns_to_treg(DEBUG_FIX_TAU_NS)
        config.delay_start_treg = _fixed_treg
        config.delay_end_treg = _fixed_treg
        print(
            f"[Debug mode] tau fixed at {DEBUG_FIX_TAU_NS:.1f} ns ({_fixed_treg} ticks), "
            f"no sweep. Record the gap between the end of Init and the start of Read on the scope, "
            f"then rerun with a different DEBUG_FIX_TAU_NS and compare."
        )
    else:
        config.delay_start_treg = ns_to_treg(1.0)  # ~0, avoids a zero-length delay
        config.delay_end_treg = ns_to_treg(DELAY_SCAN_MAX_NS)
        config.nsweep_points = (config.delay_end_treg - config.delay_start_treg) + 1

    print(
        f"Ramsey sweep: free-evolution time tau {1.0:.1f} - {DELAY_SCAN_MAX_NS:.1f} ns "
        f"({config.delay_start_treg} - {config.delay_end_treg} ticks), {N_SWEEP_POINTS} points"
    )
    print(
        f"pi/2 pulse width = {T_PI2_NS:.2f} ns -> {config.mw_pi2_treg} ticks "
        f"(corresponds to tπ={T_PI_NS}ns)"
    )
    print(
        f"MW frequency = transition center ({MW_CENTER_FMHZ_PAPER}MHz) + detuning ({RAMSEY_DETUNING_MHZ}MHz) "
        f"= {MW_FMHZ_PAPER}MHz"
    )
    print(
        f"Assumed Read/Init laser pulse width = {T_READ_NS:.0f} ns -> {config.read_treg} ticks, "
        f"assumed dark gap = {T_DARK_NS:.0f} ns -> {config.dark_pre_treg} ticks"
    )

    prog = Ramsey(config)

    print(
        "\n=== tProcessor assembly compiled successfully (Ramsey: repeated Readout -> MW, real hardware) ==="
    )
    print(prog.asm())

    # 3. Play the waveform on the board (for oscilloscope probing, no ADC analysis)
    print(
        f"\n[Running] Looping Ramsey waveform on the board ({config.reps} loops), "
        f"probe the Laser PMOD / MW DAC outputs with an oscilloscope ..."
    )
    run_with_scale("5us", prog.acquire, "100ns", soc, progress=True)
    print("[Done] Waveform playback finished.")

    # 4. Plot the pulse sequence sent to the board
    try:
        fig_dac = prog.plot_pulses()
        plt.suptitle(
            "QICK DAC Pulse Synthesis (Ramsey: repeated Readout -> MW, real board)"
        )
        plt.show()
    except Exception as e:
        print(f"Skipped DAC waveform plotting: {e}")


if __name__ == "__main__":
    main()
