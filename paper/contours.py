"""Contour rendering for Fig. 13."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes


def plot_p_contour(ax: Axes, A: np.ndarray, B: np.ndarray, Z: np.ndarray, colorbar_label: str):
    levels = np.logspace(np.log10(Z.min()), np.log10(Z.max()), num=20)
    CS = ax.contour(A, B, Z, levels=levels, colors="black")

    # Add labels on the contour lines
    ax.clabel(
        CS,
        inline=True,
        fontsize=11,
        fmt="%.4f",
        manual=False,
        # Only label every 2nd or 3rd contour
        #   use_clabeltext=True,
        #   rightside_up=True,
        inline_spacing=10,
        levels=list(levels),
    )

    # Add colormap
    quad_contour_set = ax.contourf(A, B, Z, levels=levels, alpha=0.8, cmap="viridis")
    plt.colorbar(quad_contour_set, label=colorbar_label, ax=ax)


def plot_steepest_descent_path(
    ax: Axes, path: list[tuple[float, float, float]], marker: str, label: str, color: str
):
    path_a, path_b, path_p = zip(*path)
    ax.plot(path_a, path_b, color=color, marker=marker, linewidth=1, markersize=6, label=label)
    ax.set_xlabel("a (t_CD/t_ECD)")
    ax.set_ylabel("b (t_CD/t_SWAP)")
    ax.grid(True)
    ax.legend()


def set_ticks(ax: Axes, a_min: float, a_max: float, b_min: float, b_max: float, a_step: int, b_step: int):
    xticks = np.arange(
        np.ceil(a_min / a_step) * a_step,  # Round up to next multiple of a_step
        np.floor(a_max / a_step) * a_step + a_step / 2,  # Round down to previous multiple of a_step
        a_step,
    )
    ax.set_xticks(xticks)
    yticks = np.arange(
        np.ceil(b_min / b_step) * b_step,  # Round up to next multiple of b_step
        np.floor(b_max / b_step) * b_step + b_step / 2,  # Round down to previous multiple of b_step
        b_step,
    )
    ax.set_yticks(yticks)


def add_annotate_for_point(ax: Axes, x: float, y: float):
    ax.annotate(
        f"({x:.1f}, {y:.1f})",
        xy=(x, y + 0.02),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=10,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.7),
    )
