import argparse
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar


def load_siglent_csv(filepath, col_time=0, col_val=1):
    """Automatically skip Siglent CSV headers and load time and voltage columns."""
    times, vals = [], []
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) <= max(col_time, col_val):
                continue
            try:
                times.append(float(row[col_time]))
                vals.append(float(row[col_val]))
            except ValueError:
                continue
    if not times:
        raise ValueError(
            f"No valid waveform data found in {filepath}. Check column indices."
        )
    return np.array(times), np.array(vals)


def detect_pulses(t, y, threshold_ratio=0.25, merge_gap_ns=20.0):
    """Automatically detect pulse intervals and return [(start_idx, end_idx), ...]."""
    y_centered = y - np.median(y)
    amp = np.abs(y_centered)
    thresh = threshold_ratio * np.max(amp)

    above = np.where(amp > thresh)[0]
    if len(above) == 0:
        raise ValueError(
            "No pulses detected. Check the channel data or lower threshold_ratio."
        )

    dt = np.median(np.diff(t))
    max_gap_pts = int((merge_gap_ns * 1e-9) / dt)

    pulses = []
    start = above[0]
    prev = above[0]
    for idx in above[1:]:
        if idx - prev > max_gap_pts:
            pulses.append((start, prev))
            start = idx
        prev = idx
    pulses.append((start, prev))
    return pulses


def fit_pulse(t_seg, y_seg, freq):
    """Linear least-squares quadrature fit: y = I*cos(wt) - Q*sin(wt) + C = A*cos(wt + phi) + C."""
    w = 2 * np.pi * freq
    X = np.column_stack([np.cos(w * t_seg), -np.sin(w * t_seg), np.ones_like(t_seg)])
    coeffs, _, _, _ = np.linalg.lstsq(X, y_seg, rcond=None)
    I, Q, C = coeffs
    amp = np.hypot(I, Q)
    phase_deg = np.degrees(np.arctan2(Q, I))
    y_fit = X @ coeffs
    rss = np.sum((y_seg - y_fit) ** 2)
    return amp, phase_deg, C, y_fit, rss


def estimate_carrier_freq(t, y, pulses, f_min=40e6, f_max=200e6):
    """Estimate the carrier frequency by minimizing total residual sum of squares across all pulses."""

    def total_rss(freq):
        rss_sum = 0.0
        for s, e in pulses:
            trim = 1 if (e - s) > 15 else 0
            _, _, _, _, rss = fit_pulse(
                t[s + trim : e + 1 - trim], y[s + trim : e + 1 - trim], freq
            )
            rss_sum += rss
        return rss_sum

    freqs_scan = np.linspace(f_min, f_max, 1601)
    f_init = freqs_scan[np.argmin([total_rss(f) for f in freqs_scan])]
    res = minimize_scalar(
        total_rss, bounds=(f_init - 5e6, f_init + 5e6), method="bounded"
    )
    return res.x


def wrap_180(deg):
    """Wrap phase difference to (-180, 180]."""
    return (deg + 180) % 360 - 180


def analyze_pulse_phases(
    csv_path,
    freq=None,
    col_time=0,
    col_val=1,
    threshold_ratio=0.25,
    merge_gap_ns=20.0,
    plot=True,
    save_fig=None,
):
    """
    Main analysis function: load CSV, detect pulses, fit phases, and optionally plot results.

    Args:
        csv_path: Path to the CSV file.
        freq: Carrier frequency in Hz (e.g., 100e6). Auto-estimated if None.
        col_time: Time column index (default: 0).
        col_val: Voltage column index (default: 1 for single-channel; typically 2 for CH2 in dual-channel).
        plot: Whether to display the plot window.
        save_fig: Output path to save the figure (e.g., "result.png"), or None to skip saving.

    Returns:
        results: List of dictionaries containing fit metrics for each pulse.
    """
    t, y = load_siglent_csv(csv_path, col_time=col_time, col_val=col_val)
    pulses = detect_pulses(
        t, y, threshold_ratio=threshold_ratio, merge_gap_ns=merge_gap_ns
    )

    if freq is None:
        freq = estimate_carrier_freq(t, y, pulses)
        freq_src = "auto-estimated"
    else:
        freq_src = "manual"

    print(f"File: {csv_path}")
    print(
        f"Detected {len(pulses)} pulses | Carrier frequency: {freq / 1e6:.4f} MHz ({freq_src})\n"
    )

    results = []
    for i, (s, e) in enumerate(pulses, 1):
        trim = 1 if (e - s) > 15 else 0
        ts_seg = t[s + trim : e + 1 - trim]
        y_seg = y[s + trim : e + 1 - trim]
        amp, phi, offset, _, rss = fit_pulse(ts_seg, y_seg, freq)
        rmse = np.sqrt(rss / len(ts_seg))
        results.append(
            {
                "pulse": f"P{i}",
                "start_ns": t[s] * 1e9,
                "end_ns": t[e] * 1e9,
                "amp_V": amp,
                "offset_V": offset,
                "abs_phase_deg": phi,
                "rmse_V": rmse,
                "seg_slice": (s + trim, e + 1 - trim),
            }
        )

    ref_phi = results[0]["abs_phase_deg"]
    print(
        f"{'Pulse':<6} {'Time Window (ns)':<18} {'Amp (V)':<10} {'Abs Phase (°)':<14} {'Rel to P1 (°)':<14} {'RMSE (V)':<10}"
    )
    print("-" * 76)
    for r in results:
        r["rel_phase_deg"] = wrap_180(r["abs_phase_deg"] - ref_phi)
        print(
            f"{r['pulse']:<6} {r['start_ns']:6.1f} ~ {r['end_ns']:6.1f}   "
            f"{r['amp_V']:<10.4f} {r['abs_phase_deg']:<+14.2f} "
            f"{r['rel_phase_deg']:<+14.2f} {r['rmse_V']:<10.4f}"
        )

    if plot or save_fig:
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(11, 7), gridspec_kw={"height_ratios": [2, 1]}
        )

        t_min_ns = results[0]["start_ns"] - 20
        t_max_ns = results[-1]["end_ns"] + 20
        mask = (t * 1e9 >= t_min_ns) & (t * 1e9 <= t_max_ns)
        ax1.plot(
            t[mask] * 1e9,
            y[mask] * 1e3,
            color="deeppink",
            alpha=0.65,
            lw=1.5,
            label="Raw Waveform",
        )

        w = 2 * np.pi * freq
        for i, r in enumerate(results):
            s, e = r["seg_slice"]
            t_dense = np.linspace(t[s], t[e - 1], 200)
            y_dense = (
                r["amp_V"] * np.cos(w * t_dense + np.radians(r["abs_phase_deg"]))
                + r["offset_V"]
            )
            ax1.plot(
                t_dense * 1e9,
                y_dense * 1e3,
                color="navy",
                lw=1.8,
                label=f"{freq/1e6:.1f} MHz Fit" if i == 0 else None,
            )

            mid_t = (r["start_ns"] + r["end_ns"]) / 2
            peak_mv = np.max(y[s:e]) * 1e3
            ax1.text(
                mid_t,
                peak_mv + 12,
                f"{r['pulse']}\n({r['rel_phase_deg']:+.1f}°)",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="navy",
            )

        y_max_mv = np.max(np.abs(y[mask])) * 1e3
        ax1.set_ylim(-y_max_mv * 1.25, y_max_mv * 1.55)
        ax1.set_ylabel("Voltage (mV)")
        ax1.set_xlabel("Time (ns)")
        ax1.set_title(f"Pulse Phase Fit (Carrier = {freq / 1e6:.3f} MHz)")
        ax1.legend(loc="lower right")
        ax1.grid(True, alpha=0.3)

        labels = [r["pulse"] for r in results]
        rel_phases = [r["rel_phase_deg"] for r in results]
        colors = ["#e74c3c" if abs(p) < 20 else "#2980b9" for p in rel_phases]
        bars = ax2.bar(
            labels, rel_phases, color=colors, width=0.5, edgecolor="black", alpha=0.85
        )
        ax2.axhline(0, color="gray", lw=1, ls="--")
        ax2.axhline(90, color="#2980b9", lw=1, ls="--", alpha=0.5)
        ax2.axhline(-90, color="#2980b9", lw=1, ls="--", alpha=0.5)

        for bar, val in zip(bars, rel_phases):
            offset_y = 4 if val >= 0 else -12
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + offset_y,
                f"{val:+.2f}°",
                ha="center",
                va="bottom" if val >= 0 else "top",
                fontweight="bold",
            )

        ax2.set_ylabel("Phase Relative to P1 (°)")
        ax2.set_ylim(min(-25, min(rel_phases) - 25), max(115, max(rel_phases) + 25))
        ax2.grid(True, axis="y", alpha=0.3)

        plt.tight_layout()
        if save_fig:
            plt.savefig(save_fig, dpi=150)
        if plot:
            plt.show()
        else:
            plt.close(fig)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyze relative phases of multiple MW pulses from an oscilloscope CSV."
    )
    parser.add_argument("csv_path", help="Path to the exported oscilloscope CSV file")
    parser.add_argument(
        "-f",
        "--freq",
        type=float,
        default=None,
        help="Carrier frequency in MHz (e.g., 100). Auto-estimated if omitted",
    )
    parser.add_argument(
        "--col-val",
        type=int,
        default=1,
        help="Voltage column index (default: 1 for single-channel, typically 2 for CH2)",
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Optional path to save the output plot image",
    )
    args = parser.parse_args()

    freq_hz = args.freq * 1e6 if args.freq is not None else None
    analyze_pulse_phases(
        args.csv_path, freq=freq_hz, col_val=args.col_val, save_fig=args.save
    )
