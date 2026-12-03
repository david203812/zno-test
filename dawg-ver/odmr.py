"""
PulsedODMR on a real RFSoC4x2 board.

Sequence: one-time Init -> dark_pre -> repeat [MW -> dark_post -> Readout -> dark_pre]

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
import traceback

# board_setup must be imported first: it loads .env
from board_setup import (
    DAC_OFFSET_NS,
    connect_board,
    ns_to_treg,
    ns_to_offset,
    tproc_clk_mhz,
    ns_per_tick,
    build_default_config,
    Pyro4,
)

from qickdawg.nvpulsing.nvaverageprogram import NVAveragerProgram

# ==============================================================================
# 0. Connect to the board
# ==============================================================================
soc, soccfg = connect_board()


# ==============================================================================
# 1. PulsedODMR program
# ==============================================================================
class PulsedODMR(NVAveragerProgram):
    """One-time Init followed by repeated MW -> Readout sequences."""

    required_cfg = [
        "adc_channel",
        "laser_gate_pmod",
        "mw_channel",
        "mw_nqz",
        "mw_gain",
        "nsweep_points",
        "reps",
        "init_treg",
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

        # Init is emitted once, outside body() and therefore outside the reps loop.
        self.trigger(
            pins=[self.cfg.laser_gate_pmod],
            width=self.cfg.init_treg,
            adc_trig_offset=0,
            t=0,
        )
        self.wait_all()

        # DAC_OFFSET_NS is applied only to MW scheduling. Do not include it
        # in PMOD timing or any dark interval.
        self.mw_offset_treg = ns_to_offset(DAC_OFFSET_NS)
        self.mw_gap_treg = self.cfg.dark_pre_treg - self.mw_offset_treg

        if self.mw_gap_treg < 0:
            raise ValueError("dark_pre_treg must be >= DAC_OFFSET_NS in tProc ticks")

        # 保留 init_treg，保证首发 MW 排在 Init 结束后
        self.sync_all(self.cfg.init_treg + self.mw_gap_treg)

    def body(self):
        # 不传负时间；MW 的提前量由前面的等待间隔补偿
        self.pulse(ch=self.cfg.mw_channel, t=0)

        # 补回提前量，使 PMOD Readout 的时刻不随 MW offset 改变
        read_t = self.cfg.mw_treg + self.cfg.dark_post_treg + self.mw_offset_treg
        self.trigger(
            adcs=self.cfg.adcs,
            pins=[self.cfg.laser_gate_pmod],
            width=self.cfg.read_treg,
            adc_trig_offset=0,
            t=read_t,
        )

        self.wait_all()
        # 下一轮 MW 前的间隔同样缩短 offset
        self.sync_all(self.mw_gap_treg)

    def acquire(self, raw_data=False, *arg, **kwarg):
        return super().acquire(readouts_per_experiment=1, *arg, **kwarg)


# ==============================================================================
# 2. Configuration
# ==============================================================================
RABI_FREQ_MHZ = 23.0
T_PI_NS = 1.0 / (2 * RABI_FREQ_MHZ) * 1000.0  # ~21.7 ns
MW_FMHZ_PAPER = 300.0  # test frequency; adjust as needed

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
    f"Init={config.init_treg} ticks, pre-MW gap={config.dark_pre_treg} ticks, "
    f"MW={config.mw_treg} ticks, MW-to-Readout gap={config.dark_post_treg} ticks, "
    f"Readout={config.read_treg} ticks, MW-only DAC offset={DAC_OFFSET_NS} ns"
)

prog = PulsedODMR(config)

print(
    "\n=== tProcessor assembly compiled successfully "
    "(one-time Init, repeated MW-Readout) ==="
)
print(prog.asm())


# ==============================================================================
# 3. Play the waveform on the board
# ==============================================================================
print(
    f"\n[Running] Outputting PulsedODMR wave on the RFSoC ({config.reps} reps); "
    "probe Laser PMOD / MW DAC with the oscilloscope ..."
)
try:
    prog.acquire(soc, progress=True)
except Exception:
    traceback.print_exc()
    print("".join(Pyro4.util.getPyroTraceback()))
# prog.acquire(soc, progress=True)
print("[Done] Waveform playback finished.")


# ==============================================================================
# 4. Plot the pulse sequence
# ==============================================================================
try:
    prog.plot_pulses()
    plt.suptitle("PulsedODMR: one-time Init, repeated MW-Readout")
    plt.show()
except Exception as e:
    print(f"Skip DAC drawing: {e}")
