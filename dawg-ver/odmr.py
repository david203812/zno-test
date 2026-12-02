"""
PulsedODMR on a real RFSoC4x2 board.

Sequence: Laser ON (Init) -> dark -> MW pulse -> dark -> Laser ON (Read)

The tProc loops the waveform `reps` times so the Laser PMOD and MW DAC outputs
can be probed with an oscilloscope. No ADC data is analyzed.

Prerequisites
-------------
1. The QICK Pyro4 server must be running on the board:
       python -m qick.pyro
2. Define BOARD_IP / NS_PORT / PROXY_NAME / DAC_OFFSET_NS / MW_CHANNEL /
   ADC_CHANNEL / LASER_PMOD / MW_NQZ in `.env` and load it before running
   (python-dotenv does it automatically; otherwise `set -a; source .env; set +a`).
"""

from copy import copy
import matplotlib.pyplot as plt

# default_config must be imported first: it loads .env
from default_config import (
    BOARD_IP, NS_PORT, PROXY_NAME, DAC_OFFSET_NS,
    T_INIT_NS, T_DARK_NS, T_READ_NS,
    build_default_config,
)

import Pyro4
from qick import QickConfig
import qickdawg as qd
from qickdawg.nvpulsing.nvaverageprogram import NVAveragerProgram

# ==============================================================================
# 0. Connect to the board
# ==============================================================================
Pyro4.config.SERIALIZER = "pickle"
Pyro4.config.PICKLE_PROTOCOL_VERSION = 4
Pyro4.config.SERIALIZERS_ACCEPTED = {"pickle"}

print(f"[Connect] Connecting to RFSoC4x2 @ {BOARD_IP}:{NS_PORT} (proxy='{PROXY_NAME}') ...")
ns = Pyro4.locateNS(host=BOARD_IP, port=NS_PORT)
soc = Pyro4.Proxy(ns.lookup(PROXY_NAME))
soccfg = QickConfig(soc.get_cfg())

print(soccfg)

qd.soc = soc
qd.soccfg = soccfg


# ==============================================================================
# 1. PulsedODMR program
# ==============================================================================
class PulsedODMR(NVAveragerProgram):
    '''
    Init-MW-Read pulsed ODMR sequence.

    Parameters (required cfg attributes)
    -------------------------------------------------------------------
    adc_channel, laser_gate_pmod, mw_channel, mw_nqz, mw_gain,
    nsweep_points, reps                      -- same as LockinODMR
    init_treg       -- Init laser pulse width (register units)
    dark_pre_treg   -- gap between end of Init and start of MW
    mw_treg         -- MW pulse width (e.g. t_pi)
    dark_post_treg  -- gap between end of MW and start of Read
    read_treg       -- Read laser pulse width / ADC integration window
    relax_delay_treg -- delay between reps (laser and MW off)
    '''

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
        "relax_delay_treg"]

    def initialize(self):
        self.check_cfg()

        if self.cfg.mw_gain > 30000:
            assert 0, 'Microwave gain exceeds maximum value'

        # ADC integration window matches the Read laser pulse
        self.cfg.readout_integration_treg = self.cfg.read_treg
        self.setup_readout()

        self.declare_gen(ch=self.cfg.mw_channel, nqz=self.cfg.mw_nqz)

        self.set_pulse_registers(
            ch=self.cfg.mw_channel,
            style='const',
            freq=self.freq2reg(self.cfg.mw_fMHz, gen_ch=self.cfg.mw_channel),
            gain=self.cfg.mw_gain,
            length=self.cfg.mw_treg,
            phase=0)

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
            t=0)

        # MW pulse (laser is off)
        t_mw = self.cfg.init_treg + self.cfg.dark_pre_treg
        self.pulse(ch=self.cfg.mw_channel, t=t_mw - ns_to_treg(DAC_OFFSET_NS))

        # Read: laser ON and ADC trigger
        t_read = t_mw + self.cfg.mw_treg + self.cfg.dark_post_treg
        self.trigger(
            adcs=self.cfg.adcs,
            pins=[self.cfg.laser_gate_pmod],
            width=self.cfg.read_treg,
            adc_trig_offset=0,
            t=t_read)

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
#   MW_CENTER_FMHZ = soccfg['gens'][MW_CHANNEL]['f_dds'] / 2 - sweep_half_span - sweep_margin - guard
# (board wiring: MW_CHANNEL / ADC_CHANNEL / LASER_PMOD / MW_NQZ come from .env)

HYPERFINE_SPLITTING_MHZ = 104.0
N_HYPERFINE_LINES = 10
RABI_FREQ_MHZ = 23.0
T_PI_NS = 1.0 / (2 * RABI_FREQ_MHZ) * 1000.0   # ~21.7 ns
LINEWIDTH_CONV_MHZ = 46.7

MW_FMHZ_PAPER = 300.0   # test frequency, adjust as needed

TPROC_CLK_MHZ = soccfg['tprocs'][0]['f_time']
NS_PER_TICK = 1000.0 / TPROC_CLK_MHZ


def ns_to_treg(t_ns):
    return max(1, round(t_ns / NS_PER_TICK))


default_config = build_default_config(ns_to_treg, reps=10000000)  # waveform loops (for oscilloscope observation)
default_config.mw_treg = ns_to_treg(T_PI_NS)

config = copy(default_config)
config.mw_fMHz = MW_FMHZ_PAPER
config.nsweep_points = 1

print(f"tπ = {T_PI_NS:.2f} ns -> mw_treg = {config.mw_treg} ticks "
      f"({NS_PER_TICK:.4f} ns/tick @ {TPROC_CLK_MHZ} MHz tProc clock)")

prog = PulsedODMR(config)

print("\n=== tProcessor assembly compiled successfully (PulsedODMR: Init-MW-Read, real hardware) ===")
print(prog.asm())


# ==============================================================================
# 3. Play the waveform on the board (for oscilloscope probing, no ADC analysis)
# ==============================================================================
# Probe the Laser PMOD TTL output (LASER_PMOD) and the MW DAC output (MW_CHANNEL).
# The returned ADC data is discarded.
print(f"\n[Running] Outputing PulsedODMR wave on the RFSoC ({config.reps} times), "
      f"Use oscilloscope probes to detect laser PMOD / MW DAC output ...")
prog.acquire(soc, progress=True)
print("[Done] Waveform playback finished.")


# ==============================================================================
# 4. Plot the pulse sequence sent to the board
# ==============================================================================
try:
    fig_dac = prog.plot_pulses()
    plt.suptitle("QICK DAC Pulse Synthesis (PulsedODMR: Init-MW-Read, real board)")
    plt.show()
except Exception as e:
    print(f"Skip DAC drawing: {e}")
