"""
CPMG / Hahn-echo pulse sequence on a real RFSoC4x2 (QICK + qickdawg)
=====================================================================
Sequence (N = 1 is Hahn echo, N = 2, 3 are CPMG):

    Init(laser ON) -> dark_pre -> pi/2(x) -> [ tau/2N -> pi(y) -> tau/2N ] x N
                   -> pi/2(x) -> dark_post -> Read(laser ON)

tau is the total free-evolution time (excluding MW pulses) and is swept.
The spacing between neighbouring pi pulses is tau/N; the spacing between the
outer pi/2 pulses and the adjacent pi pulses is tau/2N.

The program only loops the waveform `reps` times for oscilloscope inspection
(no ADC data analysis), then plots the pulse sequence with QICK's plot_pulses().

Prerequisites
-------------
1. Start the QICK Pyro4 service on the board:  python -m qick.pyro
2. Set BOARD_IP / NS_PORT / PROXY_NAME for your board.
3. Verify MW_CHANNEL / ADC_CHANNEL / LASER_PMOD match your wiring.
"""

import matplotlib.pyplot as plt
from copy import copy

import Pyro4
from qick import QickConfig
from qick.averager_program import QickSweep
import qickdawg as qd
from qickdawg.nvpulsing.nvaverageprogram import NVAveragerProgram

DAC_OFFSET_NS = 150  # Signal-chain delay compensation; calibrate on the real setup. TODO extract as env

# ==============================================================================
# 0. Connect to the board
# ==============================================================================
BOARD_IP = "128.95.31.224"    # TODO extract as env
NS_PORT = 8888                # QICK Pyro4 Name Server port
PROXY_NAME = "myqick"         # Proxy name registered by qick_server

Pyro4.config.SERIALIZER = "pickle"
Pyro4.config.PICKLE_PROTOCOL_VERSION = 4
Pyro4.config.SERIALIZERS_ACCEPTED = {"pickle"}

print(f"[Connect] RFSoC4x2 @ {BOARD_IP}:{NS_PORT} (proxy='{PROXY_NAME}') ...")
ns = Pyro4.locateNS(host=BOARD_IP, port=NS_PORT)
soc = Pyro4.Proxy(ns.lookup(PROXY_NAME))
soccfg = QickConfig(soc.get_cfg())

print(soccfg)

qd.soc = soc
qd.soccfg = soccfg


# ==============================================================================
# 1. CPMGODMR program
# ==============================================================================
class CPMGODMR(NVAveragerProgram):
    '''
    CPMG dynamical-decoupling sequence at a fixed, on-resonance MW frequency,
    sweeping the total free-evolution time tau.

    Required cfg attributes
    -------------------------------------------------------------------
    adc_channel, laser_gate_pmod, mw_channel, mw_nqz, mw_gain, reps
    mw_fMHz             -- MW frequency (on resonance)
    mw_pi2_treg         -- pi/2 pulse length (register units)
    mw_pi_treg          -- pi pulse length (register units)
    n_pulses            -- number of refocusing pi pulses N (1 = Hahn echo)
    pi_phase_deg        -- refocusing-pulse phase relative to pi/2 (90 = CPMG, 0 = CP)
    half_gap_start_treg -- sweep start of tau/(2N) (register units)
    half_gap_end_treg   -- sweep end of tau/(2N) (register units)
    nsweep_points       -- number of tau sweep points
    init_treg           -- Init laser pulse length
    dark_pre_treg       -- dark gap between Init and first pi/2
    dark_post_treg      -- dark gap between last pi/2 and Read
    read_treg           -- Read laser pulse length / ADC integration window
    relax_delay_treg    -- delay between repetitions
    '''

    required_cfg = [
        "adc_channel",
        "laser_gate_pmod",
        "mw_channel",
        "mw_nqz",
        "mw_gain",
        "mw_fMHz",
        "mw_pi2_treg",
        "mw_pi_treg",
        "n_pulses",
        "pi_phase_deg",
        "half_gap_start_treg",
        "half_gap_end_treg",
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

        assert int(self.cfg.n_pulses) >= 1, 'n_pulses must be >= 1'

        self.cfg.readout_integration_treg = self.cfg.read_treg
        self.setup_readout()

        self.declare_gen(ch=self.cfg.mw_channel, nqz=self.cfg.mw_nqz)

        # Initial pulse registers (pi/2, phase 0). Length and phase are reset
        # before every pulse in body().
        self.set_pulse_registers(
            ch=self.cfg.mw_channel,
            style='const',
            freq=self.cfg.mw_freg,
            gain=self.cfg.mw_gain,
            length=self.cfg.mw_pi2_treg,
            phase=0)

        # Only the half gap g = tau/(2N) is swept. Each QickSweep adds a nested
        # loop (not a simultaneous sweep), so the tau/N gap between pi pulses is
        # implemented as two consecutive sync(g) calls. Hence tau = 2*N*g.
        self.gap_register = self.new_gen_reg(
            self.cfg.mw_channel, name="half_gap", init_val=self.cfg.half_gap_start_treg)

        self.add_sweep(QickSweep(self,
                                  self.gap_register,
                                  self.cfg.half_gap_start_treg,
                                  self.cfg.half_gap_end_treg,
                                  self.cfg.nsweep_points))

        self.synci(100)
        if (self.cfg.ddr4 is True) or (self.cfg.mr is True):
            self.trigger(ddr4=self.cfg.ddr4, mr=self.cfg.mr, adc_trig_offset=0)
        self.synci(100)

    def _mw_pulse(self, length_treg, phase_deg):
        """Set length/phase, play one MW pulse at the current time pointer, then advance past it.

        t=0 must be passed explicitly: after a runtime sync() on the sweep
        register, an omitted t would be compiled to a fixed time that ignores tau.
        """
        ch = self.cfg.mw_channel
        self.set_pulse_registers(
            ch=ch,
            style='const',
            freq=self.cfg.mw_freg,
            gain=self.cfg.mw_gain,
            length=length_treg,
            phase=self.deg2reg(phase_deg, gen_ch=ch))
        self.pulse(ch=ch, t=0)
        self.sync_all()

    def body(self):
        ch = self.cfg.mw_channel
        n = int(self.cfg.n_pulses)

        # --- Init: laser ON, optical pumping ---
        self.trigger(
            pins=[self.cfg.laser_gate_pmod],
            width=self.cfg.init_treg,
            adc_trig_offset=0,
            t=0)

        # --- First pi/2 pulse (x axis, phase 0) ---
        t_pulse1 = self.cfg.init_treg + self.cfg.dark_pre_treg
        self.set_pulse_registers(
            ch=ch,
            style='const',
            freq=self.cfg.mw_freg,
            gain=self.cfg.mw_gain,
            length=self.cfg.mw_pi2_treg,
            phase=self.deg2reg(0, gen_ch=ch))
        self.pulse(ch=ch, t=t_pulse1 - ns_to_treg(DAC_OFFSET_NS))
        self.sync_all()

        # --- N refocusing pi pulses (unrolled at compile time) ---
        # Each iteration: wait tau/2N, pi pulse, wait tau/2N. Consecutive
        # iterations therefore give a tau/N gap between neighbouring pi pulses.
        for _ in range(n):
            self.sync(self.gap_register.page, self.gap_register.addr)
            self._mw_pulse(self.cfg.mw_pi_treg, self.cfg.pi_phase_deg)
            self.sync(self.gap_register.page, self.gap_register.addr)

        # --- Final pi/2 pulse (x axis): maps the phase onto population ---
        self._mw_pulse(self.cfg.mw_pi2_treg, 0)
        self.sync_all(self.cfg.dark_post_treg)

        # --- Read: laser ON + ADC trigger ---
        self.trigger(
            adcs=self.cfg.adcs,
            pins=[self.cfg.laser_gate_pmod],
            width=self.cfg.read_treg,
            adc_trig_offset=0,
            t=0)

        self.wait_all()
        self.sync_all(self.cfg.relax_delay_treg)

    def acquire(self, raw_data=False, *arg, **kwarg):
        return super().acquire(readouts_per_experiment=1, *arg, **kwarg)


# ==============================================================================
# 2. Parameters (Hansen et al., arXiv:2606.19016, Fig. 6(b), App. E-F)
# ==============================================================================
# Paper values: m_I = -9/2 transition, sigma- pumping, Bext = 318.6 mT,
# fMW = 8.20 GHz, T = 5.5 K, Omega_R/2pi = 23 MHz (t_pi ~ 21.7 ns).
# Hahn echo T2 ~ 200 ns; N = 2, 3 extend it; N > 3 causes heavy sample heating.
#
# The RFSoC4x2 DAC cannot reach 8.2 GHz directly. A 300 MHz placeholder is used;
# if freq2reg raises a range error, use a value below f_dds/2 of the generator.

MW_CHANNEL = 0          # DAC channel connected to the MW chain
ADC_CHANNEL = 0         # ADC channel connected to the APD/PMT
LASER_PMOD = 0          # PMOD pin connected to the laser gate TTL
MW_NQZ = 1              # Nyquist zone of the MW frequency (1 or 2)

RABI_FREQ_MHZ = 23.0
T_PI_NS = 1.0 / (2 * RABI_FREQ_MHZ) * 1000.0   # ~21.7 ns
T_PI2_NS = T_PI_NS / 2.0                       # ~10.9 ns

MW_FMHZ_PAPER = 300.0   # Resonance frequency placeholder (no detuning)

N_PULSES = 1            # 1 = Hahn echo, 2/3 = CPMG-2/3
PI_PHASE_DEG = 90.0     # 90 = CPMG (y-axis refocusing), 0 = Carr-Purcell

TAU_SCAN_START_NS = 20.0    # Total free-evolution time tau, sweep start
TAU_SCAN_MAX_NS = 800.0     # Sweep end; covers several T2 (~200 ns)
N_SWEEP_POINTS = 40

# Oscilloscope debug switch: set to a number (ns) to hold tau fixed instead of
# sweeping it (the sweep is too fast to resolve on a scope). Set to None for the
# normal tau sweep.
DEBUG_FIX_TAU_NS = 200.0

T_INIT_NS = 200.0    # Init laser pulse length
T_DARK_NS = 30.0     # Dark gaps: Init -> first pi/2 and last pi/2 -> Read
T_READ_NS = 200.0    # Read laser pulse length / ADC integration window

TPROC_CLK_MHZ = soccfg['tprocs'][0]['f_time']   # tProc clock of the real board
NS_PER_TICK = 1000.0 / TPROC_CLK_MHZ


def ns_to_treg(t_ns):
    # Pulse/window length register; QICK requires length >= 3 ticks
    return max(3, round(t_ns / NS_PER_TICK))


def tau_ns_to_half_gap_treg(tau_ns, n):
    # tau = 2*N*g  ->  g = tau / (2N)
    return ns_to_treg(tau_ns / (2.0 * n))


assert 1 <= N_PULSES <= 3, "N > 3 causes heavy sample heating in the paper"

default_config = qd.NVConfiguration()
default_config.test = False
default_config.mw_readout_channel = 1
default_config.ddr4 = False
default_config.adc_channel = ADC_CHANNEL
default_config.mw_channel = MW_CHANNEL
default_config.mw_nqz = MW_NQZ
default_config.mw_gain = 15000          # Start with low gain, increase as needed
default_config.reps = 10000             # Number of waveform repetitions
default_config.laser_gate_pmod = LASER_PMOD

default_config.init_treg = ns_to_treg(T_INIT_NS)
default_config.dark_pre_treg = ns_to_treg(T_DARK_NS)
default_config.dark_post_treg = ns_to_treg(T_DARK_NS)
default_config.read_treg = ns_to_treg(T_READ_NS)
default_config.relax_delay_treg = ns_to_treg(1000.0)

config = copy(default_config)
config.mw_fMHz = MW_FMHZ_PAPER
config.mw_pi2_treg = ns_to_treg(T_PI2_NS)
config.mw_pi_treg = ns_to_treg(T_PI_NS)
config.n_pulses = N_PULSES
config.pi_phase_deg = PI_PHASE_DEG

if DEBUG_FIX_TAU_NS is not None:
    # Fixed tau: nsweep_points=2 is the QickSweep minimum; start == end means no sweep
    config.nsweep_points = 2
    _fixed = tau_ns_to_half_gap_treg(DEBUG_FIX_TAU_NS, N_PULSES)
    config.half_gap_start_treg = _fixed
    config.half_gap_end_treg = _fixed
    print(f"[Debug] tau fixed at {DEBUG_FIX_TAU_NS:.1f} ns (N={N_PULSES}, "
          f"tau/2N = {_fixed} ticks), no sweep.")
else:
    config.nsweep_points = N_SWEEP_POINTS
    config.half_gap_start_treg = tau_ns_to_half_gap_treg(TAU_SCAN_START_NS, N_PULSES)
    config.half_gap_end_treg = tau_ns_to_half_gap_treg(TAU_SCAN_MAX_NS, N_PULSES)

print(f"CPMG-{N_PULSES} sweep: tau {TAU_SCAN_START_NS:.1f} - {TAU_SCAN_MAX_NS:.1f} ns, "
      f"tau/2N = {config.half_gap_start_treg} - {config.half_gap_end_treg} ticks, "
      f"{N_SWEEP_POINTS} points")
print(f"pi/2 = {T_PI2_NS:.2f} ns -> {config.mw_pi2_treg} ticks, "
      f"pi = {T_PI_NS:.2f} ns -> {config.mw_pi_treg} ticks, "
      f"refocusing phase = {PI_PHASE_DEG:.0f} deg")
print(f"MW frequency = {MW_FMHZ_PAPER} MHz (on resonance)")
print(f"tau quantization step = {2 * N_PULSES * NS_PER_TICK:.3f} ns "
      f"({NS_PER_TICK:.3f} ns/tick)")

prog = CPMGODMR(config)

print(f"\n=== tProcessor assembly (CPMG N={N_PULSES}) ===")
print(prog.asm())


# ==============================================================================
# 3. Play the sequence on the board (for oscilloscope inspection; ADC data unused)
# ==============================================================================
print(f"\n[Run] Looping CPMG waveform {config.reps} times; "
      f"probe Laser PMOD / MW DAC output with an oscilloscope ...")
prog.acquire(soc, progress=True)
print("[Done] Playback finished.")


# ==============================================================================
# 4. Plot the pulse sequence sent to the board
# ==============================================================================
try:
    fig_dac = prog.plot_pulses()
    plt.suptitle(f"QICK DAC Pulse Synthesis (CPMG N={N_PULSES})")
    plt.show()
except Exception as e:
    print(f"Skipped pulse plot: {e}")
