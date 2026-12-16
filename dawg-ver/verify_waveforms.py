"""
CLI verification harness for RFSoC4x2 pulse sequences + Siglent SCPI capture.

Examples
--------
List all registered waveform tests:
    python verify_waveforms.py --list

Test all waveforms offline with synthetic scope capture (pipeline self-check):
    python verify_waveforms.py --all --dry-run

Test one or more specific waveforms against real hardware + oscilloscope:
    python verify_waveforms.py odmr
    python verify_waveforms.py ramsey cpmg --n-pulses 2 --fixed-tau-ns 120
    python verify_waveforms.py --all --save-dir ./verify_out

Adding a new waveform
---------------------
Use `@register_waveform("my_seq", description="...")` and return a `WaveformTestSpec`
describing how to build its fixed-parameter config and expected Laser/MW pulses.
"""

import argparse
from copy import copy
from dataclasses import dataclass, field
import json
import os
import sys
import time
from typing import Callable, Dict, List, Optional

import matplotlib
import numpy as np

# Load board_setup first (loads .env)
import board_setup
from board_setup import (
    DAC_OFFSET_NS,
    build_default_config,
    connect_board,
    ns_per_tick,
    ns_to_treg,
    tau_ns_to_half_gap_treg,
)
from phase_analyze import detect_pulses, estimate_carrier_freq, fit_pulse, wrap_180
import scpi


# ==============================================================================
# 1. Data structures & extensible registry
# ==============================================================================
@dataclass
class ExpectedPulse:
    name: str
    start_ns: float
    width_ns: float
    phase_deg: float = 0.0
    freq_mhz: float = 0.0


@dataclass
class ExpectedSequence:
    name: str
    laser_pulses: List[ExpectedPulse]
    mw_pulses: List[ExpectedPulse]
    total_window_ns: float
    mw_freq_mhz: float
    notes: List[str] = field(default_factory=list)


@dataclass
class WaveformTestSpec:
    name: str
    description: str
    program_cls: type
    build_config: Callable[[argparse.Namespace], object]
    build_expected: Callable[[object], ExpectedSequence]
    default_scope_scale: str = "100ns"


WAVEFORM_REGISTRY: Dict[str, WaveformTestSpec] = {}


def register_waveform(name: str, description: str, default_scope_scale: str = "100ns"):
    """Decorator to register a new pulse sequence test into the CLI harness."""

    def decorator(factory_fn):
        spec = factory_fn(name=name, description=description, default_scope_scale=default_scope_scale)
        WAVEFORM_REGISTRY[name] = spec
        return factory_fn

    return decorator


def _ticks_to_ns(ticks: int) -> float:
    return float(ticks) * ns_per_tick()


# ==============================================================================
# 2. Registered waveform test specifications (add new sequences here)
# ==============================================================================
@register_waveform(
    "odmr",
    description="PulsedODMR (repeated Readout -> dark_pre -> MW -> dark_post)",
    default_scope_scale="200ns",
)
def _make_odmr_spec(name, description, default_scope_scale):
    from odmr import MW_FMHZ_PAPER, PulsedODMR, T_PI_NS

    def build_cfg(args):
        cfg = copy(build_default_config(reps=args.reps))
        cfg.mw_fMHz = args.freq_mhz or MW_FMHZ_PAPER
        cfg.mw_treg = ns_to_treg(args.fixed_mw_ns or T_PI_NS)
        cfg.nsweep_points = 1
        return cfg

    def build_expected(cfg):
        read_ns = _ticks_to_ns(cfg.read_treg)
        dark_pre_ns = _ticks_to_ns(cfg.dark_pre_treg)
        mw_ns = _ticks_to_ns(cfg.mw_treg)
        dark_post_ns = _ticks_to_ns(cfg.dark_post_treg)

        mw_start = read_ns + dark_pre_ns
        total_ns = mw_start + mw_ns + dark_post_ns
        return ExpectedSequence(
            name="PulsedODMR",
            laser_pulses=[ExpectedPulse("L1_Read_Init", start_ns=0.0, width_ns=read_ns)],
            mw_pulses=[
                ExpectedPulse("P1_MW", start_ns=mw_start, width_ns=mw_ns, phase_deg=0.0, freq_mhz=cfg.mw_fMHz)
            ],
            total_window_ns=total_ns,
            mw_freq_mhz=cfg.mw_fMHz,
            notes=[f"Loop period = {total_ns:.1f} ns (no relax delay)"],
        )

    return WaveformTestSpec(name, description, PulsedODMR, build_cfg, build_expected, default_scope_scale)


@register_waveform(
    "rabi",
    description="Rabi (repeated Readout -> dark_pre -> MW -> dark_post, fixed width)",
    default_scope_scale="200ns",
)
def _make_rabi_spec(name, description, default_scope_scale):
    from rabi import MW_FMHZ_PAPER, Rabi, T_PI_NS

    def build_cfg(args):
        cfg = copy(build_default_config(reps=args.reps))
        cfg.mw_fMHz = args.freq_mhz or MW_FMHZ_PAPER
        mw_treg = ns_to_treg(args.fixed_mw_ns or (2.0 * T_PI_NS))
        cfg.mw_treg_start = mw_treg
        cfg.mw_treg_stop = mw_treg
        cfg.nsweep_points = 2  # minimum QickSweep points; start == stop holds width fixed
        return cfg

    def build_expected(cfg):
        read_ns = _ticks_to_ns(cfg.read_treg)
        dark_pre_ns = _ticks_to_ns(cfg.dark_pre_treg)
        mw_ns = _ticks_to_ns(cfg.mw_treg_start)
        dark_post_ns = _ticks_to_ns(cfg.dark_post_treg)

        mw_start = read_ns + dark_pre_ns
        total_ns = mw_start + mw_ns + dark_post_ns
        return ExpectedSequence(
            name="Rabi (fixed width)",
            laser_pulses=[ExpectedPulse("L1_Read_Init", start_ns=0.0, width_ns=read_ns)],
            mw_pulses=[
                ExpectedPulse("P1_MW", start_ns=mw_start, width_ns=mw_ns, phase_deg=0.0, freq_mhz=cfg.mw_fMHz)
            ],
            total_window_ns=total_ns,
            mw_freq_mhz=cfg.mw_fMHz,
            notes=[f"Fixed MW width = {mw_ns:.1f} ns ({cfg.mw_treg_start} ticks), no relax delay"],
        )

    return WaveformTestSpec(name, description, Rabi, build_cfg, build_expected, default_scope_scale)


@register_waveform(
    "ramsey",
    description="Ramsey (repeated Readout -> dark_pre -> pi/2 -> tau -> pi/2 -> dark_post)",
    default_scope_scale="200ns",
)
def _make_ramsey_spec(name, description, default_scope_scale):
    from ramsey import MW_FMHZ_PAPER, Ramsey, T_PI2_NS

    def build_cfg(args):
        cfg = copy(build_default_config(reps=args.reps))
        cfg.mw_fMHz = args.freq_mhz or MW_FMHZ_PAPER
        cfg.mw_pi2_treg = ns_to_treg(T_PI2_NS)
        tau_treg = ns_to_treg(args.fixed_tau_ns or 40.0)
        cfg.delay_start_treg = tau_treg
        cfg.delay_end_treg = tau_treg
        cfg.nsweep_points = 2
        return cfg

    def build_expected(cfg):
        read_ns = _ticks_to_ns(cfg.read_treg)
        dark_pre_ns = _ticks_to_ns(cfg.dark_pre_treg)
        pi2_ns = _ticks_to_ns(cfg.mw_pi2_treg)
        tau_ns = _ticks_to_ns(cfg.delay_start_treg)
        dark_post_ns = _ticks_to_ns(cfg.dark_post_treg)

        p1_start = read_ns + dark_pre_ns
        p2_start = p1_start + pi2_ns + tau_ns
        total_ns = p2_start + pi2_ns + dark_post_ns
        return ExpectedSequence(
            name="Ramsey (fixed tau)",
            laser_pulses=[ExpectedPulse("L1_Read_Init", start_ns=0.0, width_ns=read_ns)],
            mw_pulses=[
                ExpectedPulse("P1_pi2", start_ns=p1_start, width_ns=pi2_ns, phase_deg=0.0, freq_mhz=cfg.mw_fMHz),
                ExpectedPulse("P2_pi2", start_ns=p2_start, width_ns=pi2_ns, phase_deg=0.0, freq_mhz=cfg.mw_fMHz),
            ],
            total_window_ns=total_ns,
            mw_freq_mhz=cfg.mw_fMHz,
            notes=[f"tau = {tau_ns:.1f} ns ({cfg.delay_start_treg} ticks), no relax delay"],
        )

    return WaveformTestSpec(name, description, Ramsey, build_cfg, build_expected, default_scope_scale)


@register_waveform(
    "cpmg",
    description="CPMG / Hahn-echo (repeated Readout -> dark_pre -> CPMG -> dark_post)",
    default_scope_scale="200ns",
)
def _make_cpmg_spec(name, description, default_scope_scale):
    from cpmg import CPMG, MW_FMHZ_PAPER, PI_PHASE_DEG, T_PI2_NS, T_PI_NS

    def build_cfg(args):
        cfg = copy(build_default_config(reps=args.reps))
        cfg.mw_fMHz = args.freq_mhz or MW_FMHZ_PAPER
        cfg.mw_pi2_treg = ns_to_treg(T_PI2_NS)
        cfg.mw_pi_treg = ns_to_treg(T_PI_NS)
        cfg.n_pulses = args.n_pulses
        cfg.pi_phase_deg = PI_PHASE_DEG
        tau_ns = args.fixed_tau_ns or 120.0
        half_treg = tau_ns_to_half_gap_treg(tau_ns, args.n_pulses)
        cfg.half_gap_start_treg = half_treg
        cfg.half_gap_end_treg = half_treg
        cfg.nsweep_points = 2
        return cfg

    def build_expected(cfg):
        n = int(cfg.n_pulses)
        read_ns = _ticks_to_ns(cfg.read_treg)
        dark_pre_ns = _ticks_to_ns(cfg.dark_pre_treg)
        pi2_ns = _ticks_to_ns(cfg.mw_pi2_treg)
        pi_ns = _ticks_to_ns(cfg.mw_pi_treg)
        half_ns = _ticks_to_ns(cfg.half_gap_start_treg)
        dark_post_ns = _ticks_to_ns(cfg.dark_post_treg)

        cursor = read_ns + dark_pre_ns
        mw_pulses = [
            ExpectedPulse("P1_pi2", start_ns=cursor, width_ns=pi2_ns, phase_deg=0.0, freq_mhz=cfg.mw_fMHz)
        ]
        cursor += pi2_ns
        for i in range(n):
            cursor += half_ns
            mw_pulses.append(
                ExpectedPulse(
                    f"P{i + 2}_pi",
                    start_ns=cursor,
                    width_ns=pi_ns,
                    phase_deg=cfg.pi_phase_deg,
                    freq_mhz=cfg.mw_fMHz,
                )
            )
            cursor += pi_ns + half_ns

        mw_pulses.append(
            ExpectedPulse(f"P{n + 2}_pi2", start_ns=cursor, width_ns=pi2_ns, phase_deg=0.0, freq_mhz=cfg.mw_fMHz)
        )
        total_ns = cursor + pi2_ns + dark_post_ns
        return ExpectedSequence(
            name="Hahn Echo" if n == 1 else f"CPMG-{n}",
            laser_pulses=[ExpectedPulse("L1_Read_Init", start_ns=0.0, width_ns=read_ns)],
            mw_pulses=mw_pulses,
            total_window_ns=total_ns,
            mw_freq_mhz=cfg.mw_fMHz,
            notes=[f"N={n}, half_gap={half_ns:.1f} ns, total tau={2 * n * half_ns:.1f} ns, no relax delay"],
        )

    return WaveformTestSpec(name, description, CPMG, build_cfg, build_expected, default_scope_scale)


# ==============================================================================
# 3. Synthetic dry-run waveform generator & scope comparison engine
# ==============================================================================
def synthesize_test_capture(expected: ExpectedSequence, sample_rate_ghz: float = 4.0):
    """Generate synthetic Laser PMOD and MW DAC captures for --dry-run testing."""
    pad_ns = 30.0
    total_ns = expected.total_window_ns + 2 * pad_ns
    dt_s = 1.0 / (sample_rate_ghz * 1e9)
    n_pts = int(np.ceil((total_ns * 1e-9) / dt_s))
    t_s = np.arange(n_pts, dtype=np.float64) * dt_s
    t_ns = t_s * 1e9 - pad_ns

    rng = np.random.default_rng(0)
    v_laser = rng.normal(0.0, 0.015, size=n_pts)
    for lp in expected.laser_pulses:
        mask = (t_ns >= lp.start_ns) & (t_ns <= lp.start_ns + lp.width_ns)
        v_laser[mask] += 3.3

    v_mw = rng.normal(0.0, 0.005, size=n_pts)
    w = 2.0 * np.pi * expected.mw_freq_mhz * 1e6
    for mp in expected.mw_pulses:
        mask = (t_ns >= mp.start_ns) & (t_ns <= mp.start_ns + mp.width_ns)
        v_mw[mask] += 0.5 * np.cos(w * t_s[mask] + np.radians(mp.phase_deg))

    return t_s, v_laser, v_mw


def _detect_ttl_pulses(t_s: np.ndarray, v_ttl: np.ndarray, thresh_ratio: float = 0.5):
    """Detect high-level TTL pulses on the Laser PMOD channel."""
    vmin, vmax = np.percentile(v_ttl, 5), np.percentile(v_ttl, 95)
    if vmax - vmin < 0.3:
        return []
    thresh = vmin + thresh_ratio * (vmax - vmin)
    active = v_ttl > thresh
    edges = np.diff(active.astype(int), prepend=0, append=0)
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0] - 1
    return [(t_s[s] * 1e9, (t_s[e] - t_s[s]) * 1e9) for s, e in zip(starts, ends) if e > s]


def compare_capture_with_expected(
    t_s: np.ndarray,
    v_laser: np.ndarray,
    v_mw: np.ndarray,
    expected: ExpectedSequence,
    time_tol_ns: float,
    freq_tol_mhz: float,
    phase_tol_deg: float,
    save_path: Optional[str] = None,
):
    """Compare measured Laser PMOD and MW DAC waveforms against ExpectedSequence."""
    checks = []
    failures = []

    # --- 1. Laser PMOD checks ---
    meas_laser = _detect_ttl_pulses(t_s, v_laser)
    exp_laser = expected.laser_pulses

    # If multiple reps were captured in one scope window, slice one complete
    # Readout -> MW cycle starting just before the first unclipped Laser Readout edge.
    dt_ns = float(np.median(np.diff(t_s))) * 1e9 if len(t_s) > 1 else 2.0
    t_min_ns, t_max_ns = float(t_s[0] * 1e9), float(t_s[-1] * 1e9)
    for l_start_ns, _ in meas_laser:
        if l_start_ns <= t_min_ns + 1.5 * dt_ns:
            continue  # skip pulse clipped at the left edge of the capture window
        cycle_start_ns = l_start_ns - 10.0
        cycle_end_ns = l_start_ns + expected.total_window_ns - 10.0
        if cycle_start_ns >= t_min_ns and cycle_end_ns <= t_max_ns:
            mask = (t_s * 1e9 >= cycle_start_ns) & (t_s * 1e9 <= cycle_end_ns)
            t_s = t_s[mask]
            v_laser = v_laser[mask]
            v_mw = v_mw[mask]
            meas_laser = _detect_ttl_pulses(t_s, v_laser)
            break

    count_ok = bool(len(meas_laser) == len(exp_laser))
    checks.append(("laser_count", int(len(meas_laser)), int(len(exp_laser)), count_ok))
    if not count_ok:
        failures.append(f"Laser pulse count mismatch: got {len(meas_laser)}, expected {len(exp_laser)}")

    for i, (exp_lp, (m_start, m_width)) in enumerate(zip(exp_laser, meas_laser), 1):
        w_err = abs(m_width - exp_lp.width_ns)
        ok = bool(w_err <= time_tol_ns)
        checks.append((f"laser_{i}_width_ns", round(float(m_width), 2), round(float(exp_lp.width_ns), 2), ok))
        if not ok:
            failures.append(f"{exp_lp.name} width {m_width:.2f} ns != {exp_lp.width_ns:.2f} ns")

    # --- 2. MW pulse detection, frequency & phase fit (reusing phase_analyze.py) ---
    # Bridge intra-pulse zero-crossings (~0.65 carrier period, >= 4 ns) without merging separate pulses
    merge_gap_ns = max(4.0, 0.65 * (1000.0 / max(1.0, expected.mw_freq_mhz)))
    try:
        mw_indices = detect_pulses(t_s, v_mw, threshold_ratio=0.25, merge_gap_ns=merge_gap_ns)
    except ValueError as exc:
        mw_indices = []
        failures.append(f"MW detection failed: {exc}")

    exp_mw = expected.mw_pulses
    mw_count_ok = bool(len(mw_indices) == len(exp_mw))
    checks.append(("mw_count", int(len(mw_indices)), int(len(exp_mw)), mw_count_ok))
    if not mw_count_ok:
        failures.append(f"MW pulse count mismatch: got {len(mw_indices)}, expected {len(exp_mw)}")

    meas_mw_info = []
    if mw_indices:
        # Search around expected carrier frequency (+/- 30 MHz)
        f_exp_hz = expected.mw_freq_mhz * 1e6
        f_est_hz = estimate_carrier_freq(
            t_s, v_mw, mw_indices, f_min=max(1e6, f_exp_hz - 30e6), f_max=f_exp_hz + 30e6
        )
        f_est_mhz = float(f_est_hz / 1e6)
        freq_ok = bool(abs(f_est_mhz - expected.mw_freq_mhz) <= freq_tol_mhz)
        checks.append(("mw_freq_mhz", round(f_est_mhz, 3), round(float(expected.mw_freq_mhz), 3), freq_ok))
        if not freq_ok:
            failures.append(f"Carrier freq {f_est_mhz:.3f} MHz != {expected.mw_freq_mhz:.3f} MHz")

        ref_phi = None
        for idx, (s, e) in enumerate(mw_indices):
            trim = 1 if (e - s) > 15 else 0
            # Fit phase at the programmed carrier frequency to avoid gap-amplified frequency jitter
            amp, phi, _, _, rss = fit_pulse(t_s[s + trim : e + 1 - trim], v_mw[s + trim : e + 1 - trim], f_exp_hz)
            if ref_phi is None:
                ref_phi = phi
            rel_phi = wrap_180(phi - ref_phi)
            meas_mw_info.append(
                {
                    "start_ns": float(t_s[s] * 1e9),
                    "end_ns": float(t_s[e] * 1e9),
                    "width_ns": float((t_s[e] - t_s[s]) * 1e9),
                    "amp_V": float(amp),
                    "rel_phase_deg": float(rel_phi),
                    "rmse_V": float(np.sqrt(rss / max(1, (e + 1 - trim) - (s + trim)))),
                }
            )

        exp_ref_phi = exp_mw[0].phase_deg if exp_mw else 0.0
        for i, (exp_mp, meas_mp) in enumerate(zip(exp_mw, meas_mw_info), 1):
            w_err = abs(meas_mp["width_ns"] - exp_mp.width_ns)
            w_ok = bool(w_err <= time_tol_ns)
            checks.append((f"mw_{i}_width_ns", round(meas_mp["width_ns"], 2), round(float(exp_mp.width_ns), 2), w_ok))
            if not w_ok:
                failures.append(f"{exp_mp.name} width {meas_mp['width_ns']:.2f} ns != {exp_mp.width_ns:.2f} ns")

            exp_rel_phi = wrap_180(exp_mp.phase_deg - exp_ref_phi)
            phi_err = abs(wrap_180(meas_mp["rel_phase_deg"] - exp_rel_phi))
            phi_ok = bool(phi_err <= phase_tol_deg)
            checks.append(
                (f"mw_{i}_rel_phase_deg", round(meas_mp["rel_phase_deg"], 2), round(float(exp_rel_phi), 2), phi_ok)
            )
            if not phi_ok:
                failures.append(f"{exp_mp.name} phase {meas_mp['rel_phase_deg']:+.2f}° != {exp_rel_phi:+.2f}°")

        # Inter-pulse gap verification
        for i in range(len(meas_mw_info) - 1):
            if i + 1 >= len(exp_mw):
                break
            meas_gap = meas_mw_info[i + 1]["start_ns"] - meas_mw_info[i]["end_ns"]
            exp_gap = exp_mw[i + 1].start_ns - (exp_mw[i].start_ns + exp_mw[i].width_ns)
            gap_ok = bool(abs(meas_gap - exp_gap) <= time_tol_ns)
            checks.append((f"mw_gap_{i + 1}_{i + 2}_ns", round(float(meas_gap), 2), round(float(exp_gap), 2), gap_ok))
            if not gap_ok:
                failures.append(f"MW gap {i + 1}->{i + 2}: {meas_gap:.2f} ns != {exp_gap:.2f} ns")

        # Cross-channel dark_pre alignment check (Readout end -> first MW start)
        if meas_laser and exp_laser and exp_mw:
            l1_end = meas_laser[0][0] + meas_laser[0][1]
            if meas_mw_info[0]["start_ns"] >= l1_end:
                meas_dark_pre = meas_mw_info[0]["start_ns"] - l1_end
                exp_dark_pre = exp_mw[0].start_ns - (exp_laser[0].start_ns + exp_laser[0].width_ns)
                pre_ok = bool(abs(meas_dark_pre - exp_dark_pre) <= time_tol_ns)
                checks.append(("dark_pre_ns", round(float(meas_dark_pre), 2), round(float(exp_dark_pre), 2), pre_ok))
                if not pre_ok:
                    failures.append(
                        f"dark_pre mismatch: {meas_dark_pre:.2f} ns != {exp_dark_pre:.2f} ns "
                        f"(adjust DAC_OFFSET_NS by {meas_dark_pre - exp_dark_pre:+.1f} ns)"
                    )

    # --- 3. Optional comparison plot ---
    if save_path:
        if matplotlib.get_backend().lower() != "agg":
            import matplotlib.pyplot as plt
        else:
            import matplotlib.pyplot as plt

        t_ns = t_s * 1e9
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
        ax1.plot(t_ns, v_laser, color="#2ca02c", lw=1.2, label="Measured Laser PMOD")
        ax1.set_ylabel("Laser (V)")
        ax1.set_title(f"{expected.name}: Measured vs Expected ({'PASS' if not failures else 'FAIL'})")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="upper right")

        ax2.plot(t_ns, v_mw, color="#d95f02", lw=1.0, label="Measured MW DAC")
        for mp in meas_mw_info:
            ax2.axvspan(mp["start_ns"], mp["end_ns"], color="#fdd0a2", alpha=0.45)
        ax2.set_ylabel("MW (V)")
        ax2.set_xlabel("Time (ns)")
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc="upper right")

        fig.tight_layout()
        fig.savefig(save_path, dpi=140)
        plt.close(fig)

    return {
        "name": expected.name,
        "passed": len(failures) == 0,
        "failures": failures,
        "checks": checks,
        "notes": expected.notes,
    }


# ==============================================================================
# 4. CLI runner
# ==============================================================================
def run_single_test(spec: WaveformTestSpec, args: argparse.Namespace, soc=None):
    print(f"\n=== [{spec.name}] {spec.description} ===")
    cfg = spec.build_config(args)
    expected = spec.build_expected(cfg)

    if args.dry_run:
        t_s, v_laser, v_mw = synthesize_test_capture(expected)
    else:
        prog = spec.program_cls(cfg)
        scope_scale = args.scale or spec.default_scope_scale
        if args.skip_scope:
            prog.acquire(soc, progress=True)
            print(f"[Skip scope] Playback done. Expected {len(expected.mw_pulses)} MW pulse(s).")
            return {"name": expected.name, "passed": True, "skipped_scope": True, "failures": [], "checks": []}

        # Arm single trigger on oscilloscope before playing the RFSoC waveform
        scpi.set_scale(scope_scale)
        scpi.set_delay(0.0)
        scpi.set_trigger("SING")
        time.sleep(0.3)
        prog.acquire(soc, progress=True)
        scpi.wait_for_trigger(timeout_s=args.scope_timeout)
        t_laser, v_laser = scpi.fetch_waveform(channel=args.laser_ch)
        t_mw, v_mw = scpi.fetch_waveform(channel=args.mw_ch)
        if len(t_laser) != len(t_mw):
            raise RuntimeError(f"Channel length mismatch: {args.laser_ch}={len(t_laser)}, {args.mw_ch}={len(t_mw)}")
        t_s = t_mw

    save_path = os.path.join(args.save_dir, f"verify_{spec.name}.png") if args.save_dir else None
    report = compare_capture_with_expected(
        t_s,
        v_laser,
        v_mw,
        expected,
        time_tol_ns=args.time_tol_ns,
        freq_tol_mhz=args.freq_tol_mhz,
        phase_tol_deg=args.phase_tol_deg,
        save_path=save_path,
    )

    status = "PASS" if report["passed"] else "FAIL"
    print(f"Result: {status}")
    for metric, got, exp, ok in report["checks"]:
        mark = "OK  " if ok else "FAIL"
        print(f"  [{mark}] {metric:<22} got={got!s:<12} expected={exp!s}")
    for err in report["failures"]:
        print(f"  [!] {err}")
    return report


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="CLI waveform accuracy verification for RFSoC4x2 pulse sequences via Siglent SCPI."
    )
    parser.add_argument(
        "waveforms",
        nargs="*",
        help=f"Waveform(s) to test ({', '.join(WAVEFORM_REGISTRY.keys())}). Omit if using --all or --list.",
    )
    parser.add_argument("--all", action="store_true", help="Run all registered waveform tests.")
    parser.add_argument("--list", action="store_true", help="List available waveform tests and exit.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run offline with synthetic captures (no RFSoC board or oscilloscope required).",
    )
    parser.add_argument(
        "--dry-run-clk-mhz",
        type=float,
        default=430.08,
        help="Simulated tProc clock in MHz for --dry-run (default: 430.08).",
    )
    parser.add_argument("--skip-scope", action="store_true", help="Play waveform on board without SCPI capture.")
    parser.add_argument("--reps", type=int, default=1, help="Repetitions for scope capture (default: 1).")
    parser.add_argument("--freq-mhz", type=float, default=None, help="Override MW frequency in MHz.")
    parser.add_argument("--fixed-mw-ns", type=float, default=None, help="Override fixed MW width (ns) for ODMR/Rabi.")
    parser.add_argument("--fixed-tau-ns", type=float, default=None, help="Override fixed tau (ns) for Ramsey/CPMG.")
    parser.add_argument("--n-pulses", type=int, default=1, choices=[1, 2, 3], help="CPMG N_PULSES (default: 1).")
    parser.add_argument("--laser-ch", default="C1", help="Scope channel for Laser PMOD (default: C1).")
    parser.add_argument("--mw-ch", default="C2", help="Scope channel for MW DAC (default: C2).")
    parser.add_argument("--scale", default=None, help="Override scope timebase scale (e.g., 100ns, 5us).")
    parser.add_argument("--scope-timeout", type=float, default=10.0, help="Trigger wait timeout in seconds.")
    parser.add_argument("--time-tol-ns", type=float, default=5.0, help="Timing tolerance in ns (default: 5.0).")
    parser.add_argument("--freq-tol-mhz", type=float, default=2.0, help="Carrier frequency tolerance in MHz.")
    parser.add_argument("--phase-tol-deg", type=float, default=5.0, help="Relative phase tolerance in degrees.")
    parser.add_argument("--save-dir", default=None, help="Optional directory to save plots and JSON summary.")
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.list:
        print("Registered waveforms:")
        for name, spec in WAVEFORM_REGISTRY.items():
            print(f"  {name:<10} - {spec.description}")
        return 0

    if args.all:
        targets = list(WAVEFORM_REGISTRY.keys())
    elif args.waveforms:
        unknown = [w for w in args.waveforms if w not in WAVEFORM_REGISTRY]
        if unknown:
            parser.error(f"Unknown waveform(s): {', '.join(unknown)}. Valid: {', '.join(WAVEFORM_REGISTRY.keys())}")
        targets = args.waveforms
    else:
        parser.print_help()
        return 2

    if args.save_dir:
        matplotlib.use("Agg")
        os.makedirs(args.save_dir, exist_ok=True)

    if args.dry_run:
        import qickdawg as qd

        class _DryRunSocCfg:
            def __init__(self, clk_mhz: float):
                self._clk_mhz = clk_mhz
                self._cfg = {"tprocs": [{"f_time": clk_mhz}]}

            def __getitem__(self, key):
                return self._cfg[key]

            def us2cycles(self, us, gen_ch=None):
                return round(float(us) * self._clk_mhz)

            def cycles2us(self, cycles, gen_ch=None):
                return float(cycles) / self._clk_mhz

            def freq2reg(self, fMHz, gen_ch=None, ro_ch=None):
                return round(float(fMHz) * 1e6)

            def reg2freq(self, reg, gen_ch=None):
                return float(reg) / 1e6

            def deg2reg(self, deg, gen_ch=None):
                return round(float(deg) * 1e3)

            def reg2deg(self, reg, gen_ch=None):
                return float(reg) / 1e3

        qd.soccfg = _DryRunSocCfg(args.dry_run_clk_mhz)
        board_setup._tproc_clk_mhz = args.dry_run_clk_mhz
        board_setup._ns_per_tick = 1000.0 / args.dry_run_clk_mhz
        soc = None
        print(f"[Dry-run] Using simulated tProc clock {args.dry_run_clk_mhz} MHz ({ns_per_tick():.4f} ns/tick)")
    else:
        soc, _ = connect_board()
        if not args.skip_scope:
            print(f"[Scope] {scpi.identify_scope()}")

    reports = []
    for name in targets:
        reports.append(run_single_test(WAVEFORM_REGISTRY[name], args, soc=soc))

    if args.save_dir:
        summary_path = os.path.join(args.save_dir, "verify_summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(reports, f, indent=2)
        print(f"\nSaved verification summary to {summary_path}")

    passed_count = sum(1 for r in reports if r["passed"])
    print(f"\nSummary: {passed_count}/{len(reports)} waveform checks passed.")
    return 0 if passed_count == len(reports) else 1


if __name__ == "__main__":
    sys.exit(main())
