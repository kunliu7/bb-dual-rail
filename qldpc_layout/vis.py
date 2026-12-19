import colorsys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from .action import Action


def generate_distinct_colors(n: int) -> list[tuple[float, float, float]]:
    """
    Generate n distinct colors optimized for large numbers (up to 144)
    Uses HSV color space with varying saturation and value for better distinction
    """
    colors = []
    # Use primary and secondary levels for saturation and value
    saturations = [1.0, 0.7, 0.4]  # High, medium, low saturation
    values = [1.0, 0.7, 0.4]  # High, medium, low brightness

    # Calculate number of hue steps
    hue_steps = int(np.ceil(n / (len(saturations) * len(values))))

    # Generate colors using HSV color space
    for hue in np.linspace(0, 1, hue_steps, endpoint=False):
        for sat in saturations:
            for val in values:
                if len(colors) < n:  # Only generate as many as we need
                    rgb = colorsys.hsv_to_rgb(hue, sat, val)
                    colors.append(rgb)

    return colors[:n]


def _draw_white_grid(ax: Axes, grid: np.ndarray, vis_mode: bool = False) -> None:
    rows, cols = grid.shape
    ax.imshow(np.ones((rows, cols, 3)), extent=(0, cols, 0, rows), origin="upper")
    for row in range(grid.shape[0]):
        for col in range(grid.shape[1]):
            qubit = grid[row, col]
            if vis_mode:
                ax.text(
                    col,
                    row,
                    f"{qubit.qubit_type}{qubit.qid}",
                    color="gray",
                    # fontsize=8,
                    ha="center",
                    va="center",
                )
    # Set grid lines
    ax.set_xticks(np.arange(0, cols + 1, 1))
    ax.set_yticks(np.arange(0, rows + 1, 1))

    # Set minor ticks to position the grid lines correctly
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)

    # Add grid lines (black)
    ax.grid(which="minor", color="gray", linestyle="-", linewidth=1)

    # Hide major ticks
    ax.tick_params(which="major", bottom=False, left=False)

    # Set limits
    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(rows - 0.5, -0.5)


def draw_grid(
    grid: np.ndarray, actions: list[Action], ax: Axes | None = None, acts_interested: list[int] | None = None
) -> None:
    if ax is None:
        _, ax = plt.subplots()
    assert ax is not None
    _draw_white_grid(ax, grid)

    for act_id, act in enumerate(actions):
        xs = [act.src_coord[1], act.dst_coord[1]]
        ys = [act.src_coord[0], act.dst_coord[0]]
        mid_pt = (float(np.mean(xs)), float(np.mean(ys)))
        ax.plot([xs[0]], [ys[0]], "ro", markersize=10, color="gray")  # src_coord
        ax.plot([xs[1]], [ys[1]], "bo", markersize=10, color="gray")  # dst_coord
        ax.plot(xs, ys, color="gray")
        ax.annotate(f"{act_id}", mid_pt, color="red", fontsize=12, ha="center", va="center")
        if acts_interested is not None and act_id in acts_interested:
            ax.annotate(f"{act_id}", mid_pt, color="green", fontsize=15, ha="center", va="center")
            print(f"act {act_id}: {act.src_coord} -> {act.dst_coord}")


def draw_grid_with_actions_in_group(
    grid: np.ndarray,
    act_groups: list[list[Action]],
    coord_groups: list[list[tuple[int, int]]] | None = None,
    src_only: bool = False,
    vis_dir: bool = False,
    save_path: str | None = None,
    cmap: list[Any] | None = None,
    ax: Axes | None = None,
    group_colors: list[str] | None = None,
    vis_mode: bool = False,
    vis_act_id: bool = False,
):
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 10))
    _draw_white_grid(ax, grid, vis_mode)

    if coord_groups is None:
        coord_groups = [[act.src_coord for act in acts] for acts in act_groups]

    # colors = ["red", "blue", "green", "purple", "orange", "pink", "brown", "gray", "olive", "cyan", "magenta"]
    cnt_act = 0
    for group_id, acts in enumerate(act_groups):
        if group_colors is None:
            colors = generate_distinct_colors(len(acts)) if cmap is None else cmap
        else:
            colors = [group_colors[group_id]] * len(acts)
        for act_id, act in enumerate(acts):
            color = colors[act_id]
            cur_coord = coord_groups[group_id][act_id]
            xs = [cur_coord[1], act.dst_coord[1]]
            ys = [cur_coord[0], act.dst_coord[0]]
            mid_pt = (float(np.mean(xs)), float(np.mean(ys)))
            ax.plot([xs[0]], [ys[0]], "o", markersize=12, color=color)  # src_coord
            if not src_only:
                ax.plot([xs[1]], [ys[1]], marker=r"$\oplus$", markersize=16, color=color)  # dst_coord
            if vis_dir:
                ax.plot(xs, ys, color=color)
            if vis_act_id:
                ax.annotate(f"{cnt_act}", mid_pt, color=color, fontsize=16, ha="center", va="center")
            cnt_act += 1

    if save_path is not None:
        plt.savefig(save_path)


def draw_actions_by_steps(
    grid: np.ndarray, acts_lst: list[list[Action]], titles: list[str] | None = None, n_cols_fig: int = 2
) -> None:
    n_rows_fig = (len(acts_lst) - 1) // n_cols_fig + 1
    fig, axs = plt.subplots(n_rows_fig, n_cols_fig, figsize=(5 * n_cols_fig, n_rows_fig * 3))
    if len(acts_lst) == 1:
        assert isinstance(axs, Axes)
        axs = [axs]
    else:
        assert isinstance(axs, np.ndarray)
        axs = axs.flatten()
    if isinstance(titles, type(None)):
        titles = [f"Step {i}" for i in range(len(acts_lst))]
    for i, acts in enumerate(acts_lst):
        draw_grid(grid, acts, axs[i])
        axs[i].set_title(f"{titles[i]}")
