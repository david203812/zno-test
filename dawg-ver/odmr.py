"""
PulsedODMR on a real RFSoC4x2 board.

Sequence: repeat [Readout -> dark_pre -> MW -> dark_post] (loops back to Readout)

Init and Readout share the same PMOD gate width (read_treg == init_treg), so a
separate one-time Init block before the loop is unnecessary: the first Readout
in the loop plays that role. This also removes the first-iteration/steady-state
asymmetry that the old one-time-Init version had.

DAC_OFFSET_NS only reschedules the MW command earlier within the dark_pre gap
to compensate for MW-channel latency; it never changes PMOD/Readout timing.
Because pulse() cannot take a negative time, dark_pre_treg (ticks) must be >=
the offset (ticks). Since dark_pre_treg is now a single, uniform parameter (not
tied to Init's own width), you can size it as large as you need without
touching Init/Readout.

The tProc loops the waveform `reps` times. The Readout PMOD pulse width is
`read_treg`, configured from T_READ_NS in board_setup.py.

Prerequisites
-------------
1. The QICK Pyro4 server must be running on the board via Jupyter notebook. See README.
2. Define BOARD_IP / NS_PORT / PROXY_NAME / DAC_OFFSET_NS / MW_CHANNEL /
   ADC_CHANNEL / LASER_PMOD / MW_NQZ in `.env` and load it before running.
"""

from copy import copy
import matplotlib.pyplot as plt
from utils import format_duration_ns, plot_pulse_sequence, treg_to_ns

# board_setup must be imported first: it loads .env
from board_setup import (
    DAC_OFFSET_NS,
    connect_board,
    ns_to_treg,
    ns_to_offset,
    tproc_clk_mhz,
    ns_per_tick,
    build_default_config,
)

from qickdawg.nvpulsing.nvaverageprogram import NVAveragerProgram

# ==============================================================================
# 0. Parameters & Sequence Class
# ==============================================================================


# ==============================================================================
# 1. PulsedODMR program
# ==============================================================================
class PulsedODMR(NVAveragerProgram):
    """Repeated Readout -> MW sequence (no separate one-time Init block)."""

    required_cfg = [
        "adc_channel",
        "laser_gate_pmod",
        "mw_channel",
        "mw_nqz",
        "mw_gain",
        "nsweep_points",
        "reps",
        "dark_pre_treg",
        "mw_treg",
        "dark_post_treg",
        "read_treg",
    ]

    def initialize(self):
        self.check_cfg()

        if self.cfg.mw_gain > 30000:
            raise ValueError("Microwave gain exceeds maximum value")

        # Readout ADC integration window matches the Readout laser gate width.
        self.cfg.readout_integration_treg = self.cfg.read_treg
        self.setup_readout()

        self.declare_gen(ch=self.cfg.mw_channel, nqz=self.cfg.mw_nqz)
        self.set_pulse_registers(
            ch=self.cfg.mw_channel,
            style="const",
            freq=self.freq2reg(self.cfg.mw_fMHz, gen_ch=self.cfg.mw_channel),
            gain=self.cfg.mw_gain,
            length=self.cfg.mw_treg,
            phase=0,
        )

        self.synci(100)
        if (self.cfg.ddr4 is True) or (self.cfg.mr is True):
            self.trigger(ddr4=self.cfg.ddr4, mr=self.cfg.mr, adc_trig_offset=0)
        self.synci(100)

        # DAC_OFFSET_NS compensates MW-channel latency only: the MW command is
        # scheduled `mw_offset_treg` ticks early inside the dark_pre gap so its
        # physical output lands where it would with zero offset. PMOD timing
        # (Readout width, dark_pre, dark_post) is never touched by the offset.
        self.mw_offset_treg = ns_to_offset(DAC_OFFSET_NS)
        self.mw_gap_treg = self.cfg.dark_pre_treg - self.mw_offset_treg
        if self.mw_gap_treg < 0:
            raise ValueError(
                "dark_pre_treg must be >= DAC_OFFSET_NS converted to tProc ticks; "
                "increase T_DARK_NS or reduce DAC_OFFSET_NS."
            )

    def body(self):
        # MW, scheduled mw_offset_treg ticks early to compensate DAC latency.
        # self.pulse(ch=self.cfg.mw_channel, t=DAC_OFFSET_NS)
        self.pulse(ch=self.cfg.mw_channel, t=0)
        self.sync_all()

        # Next Readout: measured from the physical (offset-compensated) end of
        # MW, through dark_post, so Readout timing is independent of the offset.
        read_t = self.cfg.mw_treg + self.cfg.dark_post_treg
        self.trigger(
            adcs=self.cfg.adcs,
            pins=[self.cfg.laser_gate_pmod],
            width=self.cfg.read_treg,
            adc_trig_offset=0,
            t=read_t,
        )

        self.wait_all()
        # dark_pre gap before the next MW (offset compensation applied again).
        self.sync_all(self.mw_gap_treg)

    def acquire(self, raw_data=False, *arg, **kwarg):
        return super().acquire(readouts_per_experiment=1, *arg, **kwarg)

    def plot_pulses(self):
        """Plot the PulsedODMR pulse sequence with configured durations."""
        mw_ns = treg_to_ns(self, self.cfg.mw_treg)
        dark_post_ns = treg_to_ns(self, self.cfg.dark_post_treg)
        read_ns = treg_to_ns(self, self.cfg.read_treg)
        dark_pre_ns = treg_to_ns(self, self.cfg.dark_pre_treg)
        offset_treg = getattr(self, "mw_offset_treg", 0)
        offset_ns = treg_to_ns(self, offset_treg)

        blocks = [
            {
                "label": "MW",
                "mw_label": "MW (pi)",
                "duration": format_duration_ns(mw_ns),
                "width": 1.1,
                "mw": True,
            },
            {
                "label": "dark_post",
                "duration": format_duration_ns(dark_post_ns),
                "width": 1.1,
            },
            {
                "label": "Read / Init",
                "duration": format_duration_ns(read_ns),
                "width": 2.0,
                "laser": True,
                "adc": True,
            },
            {
                "label": "dark_pre",
                "duration": format_duration_ns(dark_pre_ns),
                "width": 1.1,
            },
        ]
        return plot_pulse_sequence(
            blocks,
            title="PulsedODMR Pulse Sequence (loop: MW -> Read/Init)",
            sweep_note=(
                f"Single-point / frequency-stepped ODMR (nsweep_points={self.cfg.nsweep_points}, "
                f"mw_gain={self.cfg.mw_gain})"
            ),
            reps=self.cfg.reps,
            mw_fMHz=self.cfg.mw_fMHz,
            footer_note=f"Loop repeats back to MW; DAC latency offset = {offset_ns:.1f} ns",
        )


# ==============================================================================
# 2. Configuration
# ==============================================================================
RABI_FREQ_MHZ = 23.0
T_PI_NS = 1.0 / (2 * RABI_FREQ_MHZ) * 1000.0  # ~21.7 ns
MW_FMHZ_PAPER = 300.0  # test frequency; adjust as needed


def main():
    soc, _ = connect_board()

    default_config = build_default_config(reps=10000)
    default_config.mw_treg = ns_to_treg(T_PI_NS)

    config = copy(default_config)
    config.mw_fMHz = MW_FMHZ_PAPER
    config.nsweep_points = 1

    print(
        f"tπ = {T_PI_NS:.2f} ns -> mw_treg = {config.mw_treg} ticks "
        f"({ns_per_tick():.4f} ns/tick @ {tproc_clk_mhz()} MHz tProc clock)"
    )
    print(
        f"pre-MW gap={config.dark_pre_treg} ticks, MW={config.mw_treg} ticks, "
        f"MW-to-Readout gap={config.dark_post_treg} ticks, "
        f"Readout={config.read_treg} ticks, MW-only DAC offset={DAC_OFFSET_NS} ns"
    )

    prog = PulsedODMR(config)

    print(
        "\n=== tProcessor assembly compiled successfully "
        "(repeated Readout -> MW, no separate one-time Init) ==="
    )
    print(prog.asm())

    # 3. Play the waveform on the board
    print(
        f"\n[Running] Outputting PulsedODMR wave on the RFSoC ({config.reps} reps); "
        "probe Laser PMOD / MW DAC with the oscilloscope ..."
    )
    prog.acquire(soc, progress=True)
    print("[Done] Waveform playback finished.")

    # 4. Plot the pulse sequence
    try:
        prog.plot_pulses()
        plt.suptitle("PulsedODMR: repeated Readout -> MW")
        plt.show()
    except Exception as e:
        print(f"Skip DAC drawing: {e}")


if __name__ == "__main__":
    main()
