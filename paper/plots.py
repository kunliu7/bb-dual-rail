"""Render the evaluation figures from numeric tables with NumPy and Matplotlib."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib import ticker
from matplotlib.patches import Patch

from . import DATA, read_csv, read_json
from .contours import add_annotate_for_point, plot_p_contour, plot_steepest_descent_path, set_ticks


def style(legend=16, ticks=16, titles=18):
    plt.rcParams.update(
        {
            "legend.fontsize": legend,
            "axes.labelsize": 18,
            "axes.titlesize": titles,
            "xtick.labelsize": ticks,
            "ytick.labelsize": ticks,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def fig8():
    style()
    rows = read_json(DATA / "routing.json")
    sizes = [r["n"] for r in rows]
    ranges = read_json(DATA / "fig8-ranges.json")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2))
    bins = np.arange(0, int(np.ceil(max(map(max, ranges.values())))) + 2)
    x = np.arange(len(bins) - 1)[5:]
    for key, label, marker, offset in [("fixed", "Fixed-coupler", "o", -0.2), ("torus", "This work", "x", 0.2)]:
        counts = np.histogram(ranges[key], bins=bins)[0][5:]
        left.bar(x + offset, counts, width=0.4, label=f"{label}, total: {len(ranges[key])}")
        right.plot(sizes, [r[f"{key}_long_couplers"] for r in rows], label=label, marker=marker)
    left.set_xticks(x[::2], bins[5:-1:2])
    for ax in (left, right):
        ax.grid(True, alpha=0.5)
        ax.legend()
    left.text(15, 80, "Couplers\nfor torus", ha="center", va="bottom", fontsize=17)
    for xy in [(11.5, 30), (23.5, 20)]:
        left.annotate(
            "", (15, 80), xy, arrowprops=dict(arrowstyle="<-", facecolor="tab:orange", edgecolor="tab:orange")
        )
    left.set(xlabel="Coupler Range", ylabel="#Long-range couplers")
    left.set_title("(a) Distribution of long-range couplers", y=-0.42)
    right.set_xticks(sizes, ["" if n in (90, 108) else str(n) for n in sizes], rotation=45, fontsize=12)
    right.text(500, 1000, r"$O(n)$", ha="center", va="bottom", fontsize=17)
    right.text(500, 100, r"$O(\sqrt{n})$", ha="center", va="bottom", fontsize=17)
    right.set_xlabel("Code size")
    right.set_ylabel("#Long-range couplers", fontsize=17)
    right.set_title("(b) Number of long-range couplers", y=-0.42)
    fig.tight_layout()
    return fig


def fig9():
    style()
    rows = read_json(DATA / "routing.json")
    x = np.arange(len(rows))
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axs, ["max_toric_l1", "total_l2"]):
        for prefix, label, shift in [("fixed", "Fixed-coupler design", -0.1), ("ball", "This work", 0.1)]:
            ax.bar(x + shift, [r[f"{prefix}_{metric}"] for r in rows], width=0.2, label=label)
        ax.set_xticks(x, [str(r["n"]) for r in rows])
        ax.legend()
        ax.set_xlabel("Code Size (n)")
        ax.grid(True, alpha=0.4)
    for i, row in enumerate(rows):
        fixed, ball = row["fixed_total_l2"], row["ball_total_l2"]
        reduction = (fixed - ball) / fixed * 100
        axs[1].text(i, max(fixed, ball) * 1.01, f"-{reduction:.1f}%", ha="center", va="bottom", fontsize=10)
    axs[0].set_ylabel(r"Max Toric Distance ($L_1$)")
    axs[1].ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
    axs[1].set_ylabel("Length ($L_2$) of all 2Q gates\n(unit: qubit separation)")
    fig.tight_layout()
    return fig


def fig10():
    style()
    rows = [r for r in read_json(DATA / "routing.json") if "lattice_counts" in r]
    gross = next(r for r in rows if r["n"] == 144)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.6))
    x = np.arange(len(rows))
    for prefix, label, marker, shift in [
        ("lattice", "Lattice", "o", -0.175),
        ("torus", "Torus (This work)", "x", 0.175),
    ]:
        left.plot(gross[prefix + "_counts"], label=label, marker=marker)
        right.bar(x + shift, [r[prefix + "_duration_us"] for r in rows], width=0.35, label=label)
    left.legend(loc="lower left")
    left.grid(True, alpha=0.5)
    rounds = len(gross["lattice_counts"])
    for y, label in [(144, "n"), (72, "n/2")]:
        left.hlines(y, 0, rounds, colors="gray", linestyles="--")
        left.text(rounds + 0.5, y - 5, label, ha="right", va="bottom", fontsize=12)
    left.set(xlabel="Round Id", ylabel="Routed 2Q Gates")
    left.set_title("(a) Routing performance,\n[[144,12,12]] code", y=-0.5)
    right.set_xticks(x, [str(r["n"]) for r in rows])
    right.legend()
    right.grid(True, axis="y", alpha=0.5)
    right.set(xlabel="Code Size (n)", ylabel="Duration (us)")
    right.set_title("(b) Duration, One SE Cycle,\nSwap-Wait-Swap", y=-0.5)
    fig.tight_layout()
    return fig


def fig11():
    style(14, 18)
    models = read_json(DATA / "fig11-gates.json")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, label, loc in zip(
        axes, ["duration_us", "p2q"], ["Duration (us)", "2Q Gate Error Rate"], ["best", "upper left"]
    ):
        for (name, series), marker in zip(models.items(), ["o", "s", "D", "x"], strict=True):
            ax.plot(np.arange(1, 12), series[metric], label=name, marker=marker)
        ax.legend(loc=loc)
        ax.grid(True, alpha=0.4)
        ax.set(xlabel="2Q Gate Range", ylabel=label)
    fig.tight_layout()
    return fig


def fig12():
    style(16, 18, 20)
    colors = {
        "residual": "tab:blue",
        "false_positive": "tab:orange",
        "target_loss": "tab:green",
        "control_loss": "tab:red",
    }
    labels = [
        "Residual Dephasing and Bit-flip",
        "False Positive Rate of Erasure Detection",
        "Photon Loss, Target Dual-rail",
        "Photon Loss, Control Dual-rail",
        "Converted to Erasure",
    ]
    values = read_json(DATA / "fig12-errors.json")
    fig, axs = plt.subplots(1, 2, figsize=(10.6, 6.4), sharey=True, dpi=200)
    for ax, name in zip(axs, ["with_detection", "without_detection"]):
        bottom = np.zeros(11)
        for key, series in values[name].items():
            hatched = name == "with_detection" and key != "residual"
            ax.bar(
                np.arange(1, 12),
                series,
                bottom=bottom,
                width=0.6,
                color=colors[key],
                hatch="//" if hatched else None,
            )
            bottom += series
        ax.set_xlabel("Range")
        ax.grid(True, alpha=0.3)
    axs[0].set_title("(a) $p_{2Q}$ Breakdown,\nSWS w/ Detection", y=-0.5)
    axs[0].set_ylabel("Error Rate")
    axs[1].set_title("(b) $p_{2Q}$ Breakdown,\nSWS w/o Detection", y=-0.5)
    handles = [Patch(facecolor=c, edgecolor="black") for c in colors.values()]
    handles.append(Patch(facecolor="white", edgecolor="black", hatch="//"))
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, columnspacing=0.5, handletextpad=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    return fig


def fig13():
    style(15, 18, 20)
    data = read_json(DATA / "fig13-scan.json")
    a, b = np.meshgrid(data["lifetime_ms"], data["swap_rate_per_us"])
    z = np.asarray(data["p2q"])
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_p_contour(ax, a, b, z, r"$p_{2Q}(5)$")
    plot_steepest_descent_path(ax, data["path"], ".", "Steepest Descent Path", "red")
    ax.plot(0.5, 5, color="blue", marker="s", label="Current Device", markersize=8)
    add_annotate_for_point(ax, 0.5, 5)
    set_ticks(ax, 0.45, 2.2, 4.5, 6, 0.5, 0.2)
    ax.grid(True)
    ax.legend(loc="upper left")
    ax.set_xlabel(r"$T_1^{cav} = T_1^{dr}$ (ms)")
    ax.set_ylabel(r"$\beta = 1/t_{\mathrm{SWAP}}$ ($\mu s^{-1}$)")
    fig.tight_layout()
    return fig


def fig14():
    # The source created this axis under Fig. 13's style, then updated the legend.
    style(15, 18, 20)
    fig, ax = plt.subplots(figsize=(8, 5))
    style(17, 18, 20)
    rows = read_csv(DATA / "fig14-parameters.csv")
    labels = read_json(DATA / "fig14-annotations.json")
    for key, label, marker, color in [
        ("sws_wodetv2", "SWS w/o Detection", "d", "tab:blue"),
        ("swsv2", "SWS w/ Detection", "o", "tab:orange"),
    ]:
        pairs = sorted(
            (float(r["p2q_plot"]), int(r["errors"]) / int(r["shots"]) / 4)
            for r in rows
            if r["task_id"].startswith(key + "_")
        )
        x, y = np.asarray(pairs).T
        # Historical fit for circuit distance four, polynomial degree two.
        design = np.vstack([x**i for i in range(3)]).T
        c = np.linalg.lstsq(design, np.log(y / x**2), rcond=None)[0]
        grid = np.logspace(np.log10(labels[key][0] - 1e-3), np.log10(labels[key][-1]) + 1e-3, 200)
        fit = grid**2 * np.exp(c[0] + c[1] * grid + c[2] * grid**2)
        ax.scatter(x[1:-1], y[1:-1], label=label, marker=marker, color=color, linewidths=3)
        ax.scatter(x[[0, -1]], y[[0, -1]], marker=marker, color=color, edgecolors="black", linewidths=3)
        ax.loglog(grid, fit, color=color, linewidth=0.8)
        for i, va, ha, shift in [(0, "top", "left", -0.003), (-1, "bottom", "right", 0.003)]:
            a, b = labels["lifetime_ms"][i], labels["swap_rate_per_us"][i]
            text = f"$T_1^{{cav}}={a:.2f}$ ms\n$t_{{SWAP}}={1 / b:.2f}$ us"
            ax.text(x[i], y[i] + shift, text, fontsize=14, va=va, ha=ha)
    locator = ticker.LogLocator(base=10.0, subs=range(1, 10), numticks=100)
    ax.xaxis.set_minor_locator(locator)
    ax.yaxis.set_minor_locator(locator)
    ax.grid(which="major", linestyle="-", linewidth=0.5, alpha=0.7)
    ax.grid(which="minor", linestyle=":", linewidth=0.3, alpha=0.5)
    ax.set(xlabel=r"Worst-case $p_{2Q}$", ylabel=r"Logical Error Rate per Cycle $p_L$")
    # Experimental marker, not a simulated point. See KNOWN_ISSUES.md.
    ax.scatter(
        0.021, 1 - (1 - 0.0891) ** 4, marker="x", linewidths=3, color="tab:red", label="Wang et al. 2025"
    )
    ax.set_ylim(2e-2, 0.4)
    ax.legend(fontsize=14, loc="upper left")
    return fig


FIGURES = {
    "cmp_long_range_couplers": fig8,
    "cmp_length_on_layout": fig9,
    "lattice_vs_torus": fig10,
    "cmp_2q_gate_impl": fig11,
    "p2q_breakdown": fig12,
    "alpha_beta_landscape": fig13,
    "cmp_LER": fig14,
}


def render(out):
    for number, (name, build) in enumerate(FIGURES.items(), 8):
        with plt.rc_context():
            fig = build()
            fig.savefig(out / (name + ".pdf"), dpi=300, bbox_inches="tight")
            fig.savefig(out / (name + ".png"), dpi=120, bbox_inches="tight")
            plt.close(fig)
        print(f"Fig. {number}  {name}")
