import time
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scpi import set_trigger, set_scale


def run_with_scale(start_scale, func, end_scale, *args, **kwargs):
    set_trigger()
    time.sleep(1)
    set_scale(start_scale)
    time.sleep(1)
    try:
        return func(*args, **kwargs)
    finally:
        set_scale(end_scale)


def treg_to_ns(prog, treg):
    """Convert tProc register ticks to nanoseconds."""
    try:
        from board_setup import ns_per_tick

        return float(treg) * ns_per_tick()
    except Exception:
        if hasattr(prog, "cycles2us"):
            return float(prog.cycles2us(treg)) * 1000.0
        if getattr(prog, "soccfg", None) is not None:
            f_time = prog.soccfg["tprocs"][0]["f_time"]
            return float(treg) * (1000.0 / f_time)
        return float(treg)


def format_duration_ns(t_ns):
    """Format a duration in ns (or us when >= 1000 ns) for timing diagram labels."""
    if t_ns >= 1000.0:
        val = t_ns / 1000.0
        return f"{val:g} us" if abs(val - round(val)) < 1e-6 else f"{val:.2f} us"
    if abs(t_ns - round(t_ns)) < 0.05:
        return f"{round(t_ns)} ns"
    return f"{t_ns:.1f} ns"


def plot_pulse_sequence(
    blocks,
    title,
    sweep_note=None,
    reps=None,
    mw_fMHz=None,
    footer_note=None,
):
    """Render a schematic multi-channel timing diagram (inspired by qick-dawg's plot_sequence).

    Parameters
    ----------
    blocks : list of dict
        Ordered timing segments. Supported keys:
        - label (str): segment name shown on the diagram
        - duration (str): formatted duration string
        - width (float, optional): schematic horizontal width (default 1.2)
        - laser (bool, optional): Laser PMOD high
        - mw (bool, optional): MW DAC active
        - adc (bool, optional): ADC readout gate high
        - mw_label (str, optional): label inside/above the MW pulse
        - sweep (bool, optional): highlight segment as a swept parameter
    title : str
        Axes title for the pulse sequence.
    sweep_note : str, optional
        Summary of the swept variable and range.
    reps : int, optional
        Number of repetitions (`cfg.reps`).
    mw_fMHz : float, optional
        Microwave frequency in MHz.
    footer_note : str, optional
        Additional hardware/timing note shown at the bottom.

    Returns
    -------
    matplotlib.figure.Figure
    """
    n_blocks = len(blocks)
    fig_width = max(10.5, min(16.0, 1.45 * n_blocks + 2.5))
    fig, ax = plt.subplots(figsize=(fig_width, 5.2))

    channels = [
        ("laser", "Laser\n(PMOD)", 2.15, "#2ca02c", "#b7e4b4"),
        ("mw", "MW\n(DAC)", 1.15, "#d95f02", "#fdd0a2"),
        ("adc", "ADC\n(Readout)", 0.15, "#1f77b4", "#b3d4f0"),
    ]
    pulse_h = 0.52

    total_w = sum(b.get("width", 1.2) for b in blocks)

    # Draw channel baselines
    for _, _, y0, edge_c, _ in channels:
        ax.plot([0, total_w], [y0, y0], color=edge_c, lw=1.3, alpha=0.8)

    x = 0.0
    for b in blocks:
        w = float(b.get("width", 1.2))
        xc = x + w / 2.0
        is_sweep = bool(b.get("sweep", False))
        label = b.get("label", "")
        dur = b.get("duration", "")

        # Vertical boundary guide
        if x > 0:
            ax.axvline(x, color="#cccccc", linestyle=":", linewidth=0.9, zorder=0)

        any_active = any(bool(b.get(key, False)) for key, *_ in channels)

        for key, _, y0, edge_c, fill_c in channels:
            if b.get(key, False):
                hatch = "///" if (is_sweep and key == "mw") else None
                rect = mpatches.FancyBboxPatch(
                    (x + 0.03, y0),
                    max(0.1, w - 0.06),
                    pulse_h,
                    boxstyle="round,pad=0.0,rounding_size=0.04",
                    facecolor=fill_c,
                    edgecolor=edge_c,
                    linewidth=1.6,
                    hatch=hatch,
                    zorder=3,
                )
                ax.add_patch(rect)

                if key == "mw":
                    inner = b.get("mw_label") or label
                    txt = f"{inner}\n{dur}" if dur else inner
                    ax.text(
                        xc,
                        y0 + pulse_h + 0.06,
                        txt,
                        ha="center",
                        va="bottom",
                        fontsize=8.5,
                        fontweight="bold",
                        color="#8c3b00",
                    )
                elif key == "laser":
                    txt = f"{label}\n{dur}" if dur else label
                    ax.text(
                        xc,
                        y0 + pulse_h / 2.0,
                        txt,
                        ha="center",
                        va="center",
                        fontsize=8.5,
                        fontweight="bold",
                        color="#155715",
                    )
                elif key == "adc":
                    txt = f"ADC\n{dur}" if dur else "ADC"
                    ax.text(
                        xc,
                        y0 + pulse_h / 2.0,
                        txt,
                        ha="center",
                        va="center",
                        fontsize=8.0,
                        fontweight="bold",
                        color="#0e4a73",
                    )

        # Gap / free-evolution annotation when no pulse is active
        if not any_active:
            y_gap = 1.40
            arrow_color = "#b22222" if is_sweep else "#555555"
            ax.annotate(
                "",
                xy=(x + w - 0.05, y_gap),
                xytext=(x + 0.05, y_gap),
                arrowprops=dict(arrowstyle="<->", color=arrow_color, lw=1.2),
            )
            txt = f"{label}\n{dur}" if dur else label
            ax.text(
                xc,
                y_gap + 0.08,
                txt,
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold" if is_sweep else "normal",
                color=arrow_color,
            )

        x += w

    ax.set_xlim(-0.15, total_w + 0.15)
    ax.set_ylim(-0.25, 3.05)
    ax.set_yticks([y0 + pulse_h / 2.0 for _, _, y0, _, _ in channels])
    ax.set_yticklabels([name for _, name, _, _, _ in channels], fontsize=9.5, fontweight="bold")
    ax.set_xticks([])
    for spine in ("top", "right", "bottom"):
        ax.spines[spine].set_visible(False)

    ax.set_title(title, fontsize=12, fontweight="bold", pad=22)

    meta_parts = []
    if reps is not None:
        meta_parts.append(f"Repeat {reps} times")
    if mw_fMHz is not None:
        meta_parts.append(f"f_MW = {mw_fMHz:g} MHz")
    meta_parts.append("Schematic (not to scale)")
    if meta_parts:
        ax.text(
            0.5,
            1.01,
            "  |  ".join(meta_parts),
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=9.5,
            color="#444444",
        )

    notes = [n for n in (sweep_note, footer_note) if n]
    if notes:
        ax.text(
            0.5,
            -0.06,
            "\n".join(notes),
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=9.0,
            color="#333333",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7f7f7", edgecolor="#cccccc"),
        )

    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    return fig

