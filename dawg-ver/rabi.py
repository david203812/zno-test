"""
Rabi Oscillation on a real RFSoC4x2 board.

Sequence: Laser ON (Init) -> dark -> MW (pulse length swept) -> dark -> Laser ON (Read)

The MW frequency is fixed and the MW pulse length is swept. The Read laser
shifts dynamically with the end of the MW pulse so that the post-MW dark gap
(`dark_post_treg`) remains constant across all sweep steps.
"""

from copy import copy
import matplotlib.pyplot as plt
from utils import format_duration_ns, plot_pulse_sequence, treg_to_ns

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

from qick.averager_program import QickSweep, merge_sweeps
from qickdawg.nvpulsing.nvaverageprogram import NVAveragerProgram

# ==============================================================================
# 0. Parameters & Sequence Class
# ==============================================================================


# ==============================================================================
# 1. Rabi program
# ==============================================================================
class Rabi(NVAveragerProgram):
    """
    Fixed MW frequency, swept MW pulse length, dynamically shifted Readout.

    Parameters (required cfg attributes)
    -------------------------------------------------------------------
    adc_channel, laser_gate_pmod, mw_channel, mw_nqz, mw_gain, reps
                       -- same as PulsedODMR
    mw_fMHz            -- fixed MW frequency
    nsweep_points      -- number of pulse-length sweep points
    init_treg          -- Init laser pulse width (register units)
    dark_pre_treg      -- gap between end of Init and start of MW
    mw_treg_start      -- MW pulse length sweep start
    mw_treg_stop       -- MW pulse length sweep stop
    dark_post_treg     -- fixed gap between end of MW and start of Read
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
        self.r_mw_len = self.new_reg(page=0, name="mw_len")

        sweep_mode = QickSweep(
            self,
            self.mw_length_register,
            start_val,
            stop_val,
            self.cfg.nsweep_points,
        )
        sweep_len = QickSweep(
            self,
            self.r_mw_len,
            self.cfg.mw_treg_start,
            self.cfg.mw_treg_stop,
            self.cfg.nsweep_points,
        )

        # Merge both sweeps into a single 1D sweep so MW length and delay step together
        self.add_sweep(merge_sweeps([sweep_mode, sweep_len]))

        self.synci(100)
        if (self.cfg.ddr4 is True) or (self.cfg.mr is True):
            self.trigger(ddr4=self.cfg.ddr4, mr=self.cfg.mr, adc_trig_offset=0)
        self.synci(100)

    def body(self):
        # 1. Init: laser ON
        self.trigger(
            pins=[self.cfg.laser_gate_pmod],
            width=self.cfg.init_treg,
            adc_trig_offset=0,
            t=0,
        )

        # 2. MW pulse (starts after Init + dark_pre)
        t_mw = self.cfg.init_treg + self.cfg.dark_pre_treg
        self.pulse(ch=self.cfg.mw_channel, t=t_mw - ns_to_treg(DAC_OFFSET_NS))

        # 3. Advance tProc time reference to the end of the current MW pulse
        self.synci(t_mw)
        self.sync(self.r_mw_len.page, self.r_mw_len.addr)

        # 4. Read: starts at a fixed dark_post_treg after the end of the MW pulse
        self.trigger(
            adcs=self.cfg.adcs,
            pins=[self.cfg.laser_gate_pmod],
            width=self.cfg.read_treg,
            adc_trig_offset=0,
            t=70,  # TODO extract as env
        )

        self.wait_all()
        self.sync_all(self.cfg.relax_delay_treg)

    def acquire(self, raw_data=False, *arg, **kwarg):
        return super().acquire(readouts_per_experiment=1, *arg, **kwarg)

    def plot_pulses(self):
        """Plot the Rabi pulse sequence with configured sweep parameters."""
        init_ns = treg_to_ns(self, self.cfg.init_treg)
        dark_pre_ns = treg_to_ns(self, self.cfg.dark_pre_treg)
        mw_start_ns = treg_to_ns(self, self.cfg.mw_treg_start)
        mw_stop_ns = treg_to_ns(self, self.cfg.mw_treg_stop)
        dark_post_ns = treg_to_ns(self, 70)
        read_ns = treg_to_ns(self, self.cfg.read_treg)
        relax_ns = treg_to_ns(self, self.cfg.relax_delay_treg)

        blocks = [
            {
                "label": "Init",
                "duration": format_duration_ns(init_ns),
                "width": 1.8,
                "laser": True,
            },
            {
                "label": "dark_pre",
                "duration": format_duration_ns(dark_pre_ns),
                "width": 1.0,
            },
            {
                "label": "MW",
                "mw_label": "MW (swept)",
                "duration": f"{format_duration_ns(mw_start_ns)} ~ {format_duration_ns(mw_stop_ns)}",
                "width": 1.6,
                "mw": True,
                "sweep": True,
            },
            {
                "label": "dark_post",
                "duration": format_duration_ns(dark_post_ns),
                "width": 1.0,
            },
            {
                "label": "Read",
                "duration": format_duration_ns(read_ns),
                "width": 1.8,
                "laser": True,
                "adc": True,
            },
            {
                "label": "relax",
                "duration": format_duration_ns(relax_ns),
                "width": 1.0,
            },
        ]
        return plot_pulse_sequence(
            blocks,
            title="Rabi Oscillation Pulse Sequence",
            sweep_note=(
                f"Sweep MW width from {format_duration_ns(mw_start_ns)} to "
                f"{format_duration_ns(mw_stop_ns)} in {self.cfg.nsweep_points} steps"
            ),
            reps=self.cfg.reps,
            mw_fMHz=self.cfg.mw_fMHz,
            footer_note=f"Readout shifts with MW end (fixed post-MW gap = 70 ticks ~ {dark_post_ns:.1f} ns)",
        )


# ==============================================================================
# 2. Configuration
# ==============================================================================
RABI_FREQ_MAX_MHZ = 36.2
T_PI_NS = 1.0 / (2 * RABI_FREQ_MAX_MHZ) * 1000.0  # ~13.8 ns

MW_FMHZ_PAPER = 300.0  # lower this if the hardware range is exceeded
MW_PULSE_SCAN_MAX_NS = 130.0


def main():
    soc, _ = connect_board()

    default_config = build_default_config(
        reps=10000
    )  # waveform loops (for oscilloscope observation)

    config = copy(default_config)
    config.mw_fMHz = MW_FMHZ_PAPER
    config.mw_treg_start = ns_to_treg(1.0)  # avoids a zero-length pulse
    config.mw_treg_stop = ns_to_treg(MW_PULSE_SCAN_MAX_NS)
    config.nsweep_points = (config.mw_treg_stop - config.mw_treg_start) + 1

    print(
        f"Rabi sweep: MW pulse width {1.0:.1f} - {MW_PULSE_SCAN_MAX_NS:.1f} ns "
        f"({config.mw_treg_start} - {config.mw_treg_stop} ticks), {config.nsweep_points} points"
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
        "\n=== tProcessor assembly compiled successfully (Rabi: Init-MW(sweep length)-Read(dynamic), real hardware) ==="
    )
    print(prog.asm())

    # 3. Play the waveform on the board (for oscilloscope probing, no ADC analysis)
    print(
        f"\n[Running] Looping Rabi waveform on the board ({config.reps} loops), "
        f"probe the Laser PMOD / MW DAC outputs with an oscilloscope ..."
    )
    prog.acquire(soc, progress=True)
    print("[Done] Waveform playback finished.")

    # 4. Plot the pulse sequence sent to the board
    try:
        fig_dac = prog.plot_pulses()
        plt.suptitle(
            "QICK DAC Pulse Synthesis (Rabi: Init-MW(sweep length)-Read(dynamic), real board)"
        )
        plt.show()
    except Exception as e:
        print(f"Skipped DAC waveform plotting: {e}")


if __name__ == "__main__":
    main()
