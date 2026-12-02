"""
RamseyODMR on a real RFSoC4x2 board.

Sequence: Init (laser ON) -> dark_pre -> pi/2 -> free evolution tau (swept)
          -> pi/2 -> dark_post -> Read (laser ON)

The tProc loops the waveform `reps` times so the Laser PMOD and MW DAC outputs
can be probed with an oscilloscope. No ADC data is analyzed.

Prerequisites
-------------
1. The QICK Pyro4 server must be running on the board:
       python -m qick.pyro
2. Set BOARD_IP / NS_PORT / PROXY_NAME to match your board.
3. Verify MW_CHANNEL / ADC_CHANNEL / LASER_PMOD match your wiring.
"""

import matplotlib.pyplot as plt
from copy import copy

import Pyro4
from qick import QickConfig
from qick.averager_program import QickSweep
import qickdawg as qd
from qickdawg.nvpulsing.nvaverageprogram import NVAveragerProgram

DAC_OFFSET_NS = 150  # Signal-chain delay compensation; must be calibrated. TODO extract as env

# ==============================================================================
# 0. Connect to the board
# ==============================================================================
BOARD_IP = "128.95.31.224"  # TODO extract as env
NS_PORT = 8888
PROXY_NAME = "myqick"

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
# 1. RamseyODMR program
# ==============================================================================
class RamseyODMR(NVAveragerProgram):
    '''
    Fixed (detuned) MW frequency, swept free-evolution time tau.

    Parameters (required cfg attributes)
    -------------------------------------------------------------------
    adc_channel, laser_gate_pmod, mw_channel, mw_nqz, mw_gain, reps
                       -- same as PulsedODMR / RabiODMR
    mw_fMHz            -- MW frequency (transition center plus a fixed detuning)
    mw_pi2_treg        -- pi/2 pulse width (register units)
    delay_start_treg   -- tau sweep start
    delay_end_treg     -- tau sweep end
    nsweep_points      -- number of tau sweep points
    init_treg          -- Init laser pulse width
    dark_pre_treg      -- gap between end of Init and first pi/2
    dark_post_treg     -- gap between end of second pi/2 and start of Read
    read_treg          -- Read laser pulse width / ADC integration window
    relax_delay_treg   -- delay between reps
    '''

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
        "init_treg",
        "dark_pre_treg",
        "dark_post_treg",
        "read_treg",
        "relax_delay_treg"]

    def initialize(self):
        self.check_cfg()

        if self.cfg.mw_gain > 30000:
            assert 0, 'Microwave gain exceeds maximum value'

        self.cfg.readout_integration_treg = self.cfg.read_treg
        self.setup_readout()

        self.declare_gen(ch=self.cfg.mw_channel, nqz=self.cfg.mw_nqz)

        # pi/2 pulse: fixed frequency, length and gain; phase 0
        self.set_pulse_registers(
            ch=self.cfg.mw_channel,
            style='const',
            freq=self.cfg.mw_freg,
            gain=self.cfg.mw_gain,
            length=self.cfg.mw_pi2_treg,
            phase=0)

        # tau is a separate register that is linearly swept; body() adds it to
        # the tProc time pointer via sync().
        self.delay_register = self.new_gen_reg(
            self.cfg.mw_channel, name="delay", init_val=self.cfg.delay_start_treg)

        self.add_sweep(QickSweep(self,
                                  self.delay_register,
                                  self.cfg.delay_start_treg,
                                  self.cfg.delay_end_treg,
                                  self.cfg.nsweep_points))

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

        # First pi/2 pulse (laser is off).
        # DAC_OFFSET_NS is intentionally not subtracted here: the later pulses
        # are timed from the sync() pointer and do not apply it, so subtracting
        # it would shift this pulse relative to the rest of the sequence.
        t_pulse1 = self.cfg.init_treg + self.cfg.dark_pre_treg
        self.pulse(ch=self.cfg.mw_channel, t=t_pulse1 - ns_to_treg(DAC_OFFSET_NS))
        self.sync_all()

        # Free evolution: MW off, wait for the swept tau
        self.sync(self.delay_register.page, self.delay_register.addr)

        # Second pi/2 pulse.
        # t=0 must be passed explicitly. If t is omitted, pulse()/trigger()
        # compute a static time at compile time that ignores the runtime tau
        # inserted by sync(), so the pulse would not move with tau. t=0 plays
        # at the current time pointer, which sync() has already advanced.
        self.pulse(ch=self.cfg.mw_channel, t=0)
        self.sync_all(self.cfg.dark_post_treg)

        # Read: laser ON and ADC trigger
        self.trigger(
            adcs=self.cfg.adcs,
            pins=[self.cfg.laser_gate_pmod],
            width=self.cfg.read_treg,
            adc_trig_offset=0,
            t=ns_to_treg(250))

        self.wait_all()
        self.sync_all(self.cfg.relax_delay_treg)

    def acquire(self, raw_data=False, *arg, **kwarg):
        return super().acquire(readouts_per_experiment=1, *arg, **kwarg)


# ==============================================================================
# 2. Configuration
# ==============================================================================
# The RFSoC4x2 DAC usually cannot reach 8.2 GHz. If the MW frequency is out of
# range, freq2reg raises a RuntimeError. In that case lower the frequency, e.g.:
#   MW_FIXED_FMHZ = soccfg['gens'][MW_CHANNEL]['f_dds'] / 2 - guard

MW_CHANNEL = 0          # DAC channel wired to the MW chain
ADC_CHANNEL = 0         # ADC channel wired to the APD/PMT output
LASER_PMOD = 0          # PMOD pin wired to the laser shutter/AOM TTL
MW_NQZ = 1              # Nyquist zone (1 or 2), depends on fMW

T_PI_NS = 13.8
T_PI2_NS = T_PI_NS / 2.0     # ~6.9 ns

MW_CENTER_FMHZ_PAPER = 300.0   # transition center placeholder; lower if the hardware range is exceeded
RAMSEY_DETUNING_MHZ = 60.0     # fixed detuning (expected oscillation frequency)
MW_FMHZ_PAPER = MW_CENTER_FMHZ_PAPER + RAMSEY_DETUNING_MHZ

DELAY_SCAN_MAX_NS = 70.0
N_SWEEP_POINTS = 60

# Oscilloscope debug switch.
# The loop order is reps (outer) -> tau (inner), so a scope sees all tau values
# overlaid. Set DEBUG_FIX_TAU_NS to a number to hold tau fixed and compare the
# Read pulse position between runs with different values. Set to None for the
# normal tau sweep.
DEBUG_FIX_TAU_NS = 52.0

T_INIT_NS = 200.0    # Init laser pulse width
T_DARK_NS = 30.0     # Init->pi/2 and pi/2->Read gaps
T_READ_NS = 200.0    # Read laser pulse width / ADC integration window

TPROC_CLK_MHZ = soccfg['tprocs'][0]['f_time']
NS_PER_TICK = 1000.0 / TPROC_CLK_MHZ


def ns_to_treg(t_ns):
    # Pulse/window widths: QICK requires length >= 3 ticks
    return max(3, round(t_ns / NS_PER_TICK))


def ns_to_offset(t_ns):
    # Pure time offsets: may be 0
    return max(0, round(t_ns / NS_PER_TICK))


default_config = qd.NVConfiguration()
default_config.test = False
default_config.mw_readout_channel = 1
default_config.ddr4 = False
default_config.adc_channel = ADC_CHANNEL
default_config.mw_channel = MW_CHANNEL
default_config.mw_nqz = MW_NQZ
default_config.mw_gain = 15000  # start low, increase as needed
default_config.reps = 10000     # number of waveform loops (for oscilloscope observation)
default_config.laser_gate_pmod = LASER_PMOD

default_config.init_treg = ns_to_treg(T_INIT_NS)
default_config.dark_pre_treg = ns_to_treg(T_DARK_NS)
default_config.dark_post_treg = ns_to_treg(T_DARK_NS)
default_config.read_treg = ns_to_treg(T_READ_NS)
default_config.relax_delay_treg = ns_to_treg(1000.0)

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
    print(f"[Debug mode] tau fixed at {DEBUG_FIX_TAU_NS:.1f} ns ({_fixed_treg} ticks), "
          f"no sweep. Record the gap between the end of Init and the start of Read on the scope, "
          f"then rerun with a different DEBUG_FIX_TAU_NS and compare.")
else:
    config.nsweep_points = N_SWEEP_POINTS
    config.delay_start_treg = ns_to_treg(1.0)                    # ~0, avoids a zero-length delay
    config.delay_end_treg = ns_to_treg(DELAY_SCAN_MAX_NS)

print(f"Ramsey sweep: free-evolution time tau {1.0:.1f} - {DELAY_SCAN_MAX_NS:.1f} ns "
      f"({config.delay_start_treg} - {config.delay_end_treg} ticks), {N_SWEEP_POINTS} points")
print(f"pi/2 pulse width = {T_PI2_NS:.2f} ns -> {config.mw_pi2_treg} ticks "
      f"(corresponds to tπ={T_PI_NS}ns)")
print(f"MW frequency = transition center ({MW_CENTER_FMHZ_PAPER}MHz) + detuning ({RAMSEY_DETUNING_MHZ}MHz) "
      f"= {MW_FMHZ_PAPER}MHz")
print(f"Assumed Init/Read laser pulse width = {T_INIT_NS:.0f} ns -> {config.init_treg} ticks, "
      f"assumed dark gap = {T_DARK_NS:.0f} ns -> {config.dark_pre_treg} ticks")

prog = RamseyODMR(config)

print("\n=== tProcessor assembly compiled successfully (RamseyODMR: Init-pi/2-tau-pi/2-Read, real hardware) ===")
print(prog.asm())


# ==============================================================================
# 3. Play the waveform on the board (for oscilloscope probing, no ADC analysis)
# ==============================================================================
print(f"\n[Running] Looping RamseyODMR waveform on the board ({config.reps} loops), "
      f"probe the Laser PMOD / MW DAC outputs with an oscilloscope ...")
prog.acquire(soc, progress=True)
print("[Done] Waveform playback finished.")


# ==============================================================================
# 4. Plot the pulse sequence sent to the board
# ==============================================================================
try:
    fig_dac = prog.plot_pulses()
    plt.suptitle("QICK DAC Pulse Synthesis (RamseyODMR: Init-pi/2-tau-pi/2-Read, real board)")
    plt.show()
except Exception as e:
    print(f"Skipped DAC waveform plotting: {e}")
