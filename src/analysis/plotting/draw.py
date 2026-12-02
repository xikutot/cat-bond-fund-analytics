from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import Colormap, LogNorm, Normalize, SymLogNorm
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.ticker import (
    Formatter,
    FuncFormatter,
    LogLocator,
    MaxNLocator,
    ScalarFormatter,
)

from analysis import utils

TITLE_SIZE: int = 28
HEATMAP_CMAP: str = "RdYlGn"


def symlog_norm(values: np.ndarray, *, linthresh: float) -> SymLogNorm:
    """Map signed values onto a diverging palette with zero at its centre."""
    magnitudes = np.abs(values[np.isfinite(values)])
    limit = max(float(np.max(magnitudes, initial=0.0)), linthresh)
    return SymLogNorm(linthresh=linthresh, vmin=-limit, vmax=limit)


def symlog_ticks(norm: Normalize) -> list[float] | None:
    """Return boundary ticks for a symlog colour scale, if it has any."""
    if not isinstance(norm, SymLogNorm) or norm.vmin is None or norm.vmax is None:
        return None
    candidates = [norm.vmin, -norm.linthresh, 0.0, norm.linthresh, norm.vmax]
    return sorted({value for value in candidates if norm.vmin <= value <= norm.vmax})


def log_ticks(norm: LogNorm) -> list[float]:
    """Return the scale's limits plus the usual subdivisions of each decade."""
    vmin, vmax = norm.vmin, norm.vmax
    if vmin is None or vmax is None:
        raise ValueError("LogNorm needs vmin and vmax")
    low, high = float(vmin), float(vmax)
    locator = LogLocator(base=10, subs="all")
    values = [value for value in locator.tick_values(low, high) if low <= value <= high]
    return sorted({low, high, *values})


def log_norm(values: pd.DataFrame, *, vmax: float, error: str) -> LogNorm:
    """Build a positive-only log colour norm for a matrix."""
    finite = values.to_numpy(dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0 or np.any(finite <= 0):
        raise ValueError(error)
    return LogNorm(vmin=float(finite.min()), vmax=vmax)


def subplots(*, figsize: tuple[float, float]) -> tuple[Figure, Axes]:
    """Create a figure pyplot does not track, so it shows only when displayed."""
    fig, ax = plt.subplots(figsize=figsize)
    plt.close(fig)
    return fig, ax


def log_percent_ticks(ax: Axes, *, count: int = 8) -> None:
    """Place log-return ticks at round simple-return percentages."""
    low, high = ax.get_ylim()
    simple_low, simple_high = np.expm1([low, high])
    levels = np.asarray(
        MaxNLocator(nbins=count).tick_values(simple_low, simple_high),
        dtype=float,
    )
    visible = levels[(levels > -1) & (levels >= simple_low) & (levels <= simple_high)]
    labels = [
        f"{level:.0%}"
        if np.isclose(level * 100, round(level * 100))
        else f"{level:.1%}"
        for level in visible
    ]
    ax.set_yticks(np.log1p(visible), labels=labels)


def lines(
    series: pd.DataFrame,
    *,
    title: str,
    ylabel: str,
    percent: bool = False,
    logy: bool = False,
    colors: Mapping[str, str] | None = None,
    figsize: tuple[float, float] = (15, 7),
) -> Figure:
    fig, ax = subplots(figsize=figsize)
    color = None if colors is None else [colors[name] for name in series.columns]
    series.plot(ax=ax, color=color)

    ax.set(ylabel=ylabel, xlabel="")
    ax.set_title(title, fontsize=TITLE_SIZE)
    if logy:
        ax.set_yscale("log")
    if percent:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0%}"))
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize="small")
    fig.tight_layout()
    fig.subplots_adjust(right=0.68)

    return fig


def heatmap(
    data: pd.DataFrame,
    ax: Axes,
    *,
    title: str,
    color_label: str,
    cmap: str | Colormap = HEATMAP_CMAP,
    norm: Normalize | None = None,
    colorbar_format: Formatter | None = None,
    colorbar_ticks: Sequence[float] | None = None,
    x_tick_count: int | None = None,
) -> AxesImage:
    """Colour a matrix into ``ax`` and return its image."""
    values = data.to_numpy(dtype=float)
    if norm is None:
        linthresh = max(float(np.nanquantile(np.abs(values), 0.98)), 0.001)
        norm = symlog_norm(values, linthresh=linthresh)

    columns = [str(name) for name in data.columns]
    image = ax.imshow(
        np.ma.masked_invalid(values),
        aspect="auto",
        interpolation="none",
        cmap=cmap,
        norm=norm,
    )
    ax.set_xlim(-0.5, len(columns) - 0.5)
    ax.set_yticks(range(len(data.index)), labels=[str(name) for name in data.index])
    ax.yaxis.tick_right()

    if x_tick_count is None:
        positions = list(range(len(columns)))
    else:
        locator = MaxNLocator(nbins=x_tick_count, integer=True, prune="both")
        positions = [int(v) for v in locator.tick_values(-0.5, len(columns) - 0.5)]
    labels = [columns[position] for position in positions]
    ax.set_xticks(positions, labels=labels, rotation=45, ha="right")
    ax.tick_params(axis="both", labelsize=8)
    ax.set_title(title, fontsize=TITLE_SIZE)
    if colorbar_format is None and isinstance(norm, SymLogNorm):
        colorbar_format = ScalarFormatter()
    ax.figure.colorbar(
        image,
        ax=ax,
        label=color_label,
        location="left",
        ticks=colorbar_ticks if colorbar_ticks is not None else symlog_ticks(norm),
        format=colorbar_format,
    )
    utils.expect(ax.get_figure(root=True), Figure).tight_layout()
    return image


def annotate(ax: Axes, labels: pd.DataFrame) -> None:
    """Write cell text on a matrix axes over a translucent light box."""
    for row in range(labels.shape[0]):
        for column in range(labels.shape[1]):
            label = labels.iat[row, column]
            if pd.isna(label) or label == "":
                continue
            ax.text(
                column,
                row,
                str(label),
                ha="center",
                va="center",
                fontsize=9,
                color="black",
                bbox={
                    "facecolor": "white", "edgecolor": "none", "alpha": 0.35, "pad": 0.2
                },
            )
