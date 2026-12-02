"""Build views for the notebook without displaying them at build time."""

from collections.abc import Sequence
from textwrap import shorten

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import Colormap, Normalize, to_hex
from matplotlib.figure import Figure
from matplotlib.ticker import (
    FormatStrFormatter,
    Formatter,
    FuncFormatter,
    PercentFormatter,
)

from analysis import columns as col
from analysis import utils
from analysis.plotting import buckets, draw, views


def _return_format() -> Formatter:
    return PercentFormatter(xmax=1, decimals=1)


def _shade_groups(
    groups: Sequence[tuple[Sequence[str], str, tuple[float, float]]],
) -> dict[str, str]:
    """Shade named series within colormap ranges, rejecting duplicate names."""
    colors: dict[str, str] = {}
    for names, cmap_name, (low, high) in groups:
        cmap = plt.get_cmap(cmap_name)
        for position, name in enumerate(names):
            name = str(name)
            if name in colors:
                raise ValueError(f"Duplicate series name: {name}")
            shade = low + (high - low) * position / max(len(names) - 1, 1)
            colors[name] = to_hex(cmap(shade))
    return colors


def _factor_colors(names: Sequence[str]) -> dict[str, str] | None:
    """Shade known factors by class, leaving unknown series to matplotlib."""
    factors = {factor.label: factor for factor in col.FACTORS}
    if any(name not in factors for name in names):
        return None

    groups: dict[col.FactorGroup, list[str]] = {}
    for name in names:
        groups.setdefault(factors[name].group, []).append(name)
    return _shade_groups(
        [(members, group.cmap, (0.45, 0.95)) for group, members in groups.items()]
    )


def grouped_lines(
    groups: Sequence[tuple[pd.DataFrame, str, tuple[float, float]]],
    *,
    title: str,
    ylabel: str,
    start: str | pd.Timestamp | None = None,
) -> Figure:
    """Draw arbitrary series groups, shading each group on its own colormap."""
    if not groups:
        raise ValueError("At least one series group is needed")

    frames = [frame for frame, _, _ in groups]
    colors = _shade_groups(
        [
            (list(frame.columns), cmap_name, bounds)
            for frame, cmap_name, bounds in groups
        ]
    )

    values = pd.concat(frames, axis=1).sort_index()
    if start is not None:
        values = values.loc[pd.Timestamp(start) :]
    if values.empty:
        raise ValueError("No observations for grouped lines")

    return draw.lines(values, title=title, ylabel=ylabel, colors=colors)


def _time_heatmap(
    data: pd.DataFrame,
    *,
    title: str,
    color_label: str,
    cmap: str | Colormap = draw.HEATMAP_CMAP,
    norm: Normalize | None = None,
    colorbar_format: Formatter | None = None,
    colorbar_ticks: Sequence[float] | None = None,
) -> Figure:
    """Draw a dated matrix with twelve sampled date labels."""
    matrix = data.T.rename(columns=lambda date: date.strftime("%Y-%m"))
    fig, ax = draw.subplots(figsize=(14, max(5, len(data.columns) * 0.32)))
    draw.heatmap(
        matrix,
        ax,
        title=title,
        color_label=color_label,
        cmap=cmap,
        norm=norm,
        colorbar_format=colorbar_format,
        colorbar_ticks=colorbar_ticks,
        x_tick_count=12,
    )
    return fig


def monthly_heatmap(
    returns: pd.DataFrame,
    *,
    columns: Sequence[str] | None = None,
    start: str | pd.Timestamp | None = None,
    title: str = "Monthly returns",
) -> Figure:
    data = views.window(returns, columns, start).dropna(axis=1, how="all")
    if data.empty:
        raise ValueError("No return data available for the heatmap.")

    return _time_heatmap(
        data,
        title=title,
        color_label="Monthly return",
        colorbar_format=_return_format(),
    )


def rolling_returns(
    returns: pd.DataFrame,
    *,
    columns: Sequence[str] | None = None,
    window: int = 12,
    start: str | pd.Timestamp | None = None,
    title: str = "Rolling {window}-month returns",
) -> Figure:
    values = views.rolling_returns(
        returns, window_months=window, columns=columns, start=start
    )

    return draw.lines(
        values,
        title=title.format(window=window),
        ylabel=f"Rolling {window}-month return",
        percent=True,
        colors=_factor_colors(list(values.columns)),
    )


def rolling_returns_heatmap(
    returns: pd.DataFrame,
    *,
    columns: Sequence[str] | None = None,
    window: int = 12,
    start: str | pd.Timestamp | None = None,
    title: str = "Rolling {window}-month returns",
) -> Figure:
    rolling = views.rolling_returns(
        returns, window_months=window, columns=columns, start=start
    )

    return _time_heatmap(
        rolling,
        title=title.format(window=window),
        color_label="Return",
        colorbar_format=_return_format(),
    )


def _correlation_view(
    frame: pd.DataFrame,
    rows: Sequence[str],
    columns: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    values, bucket_values = views.correlation_view(frame, rows=rows, columns=columns)
    display = values.rename(
        columns=lambda name: shorten(str(name), width=18, placeholder="…")
        if name
        else ""
    )
    return display, bucket_values


def correlation_heatmap(
    frame: pd.DataFrame,
    *,
    rows: Sequence[str],
    columns: Sequence[str],
    title: str = "Correlation matrix",
) -> Figure:
    display, _ = _correlation_view(frame, rows, columns)
    fig, ax = draw.subplots(figsize=(14, max(8, len(display.index) * 0.32)))
    draw.heatmap(
        display,
        ax,
        title=title,
        color_label="Correlation",
        cmap="RdBu_r",
        norm=Normalize(vmin=-1.0, vmax=1.0),
    )
    return fig


def bucketed_correlation_heatmap(
    frame: pd.DataFrame,
    *,
    rows: Sequence[str],
    columns: Sequence[str],
    title: str = "Correlation matrix",
) -> Figure:
    display, bucket_values = _correlation_view(frame, rows, columns)
    return buckets.bucketed_matrix(
        display,
        bucket_values=bucket_values,
        title=title,
        color_label="Correlation",
        unit=" mo",
        header="Overlap",
        norm=Normalize(vmin=-1.0, vmax=1.0),
        figsize=(14, max(8, len(display.index) * 0.32)),
    )


def bucketed_exposure_heatmap(
    exposures: pd.DataFrame,
    *,
    sort_funds: bool = True,
    title: str = "Factor exposures",
    color_label: str = "pp per 1 SD factor move (fixed common-window SD)",
) -> Figure:
    """Show exposure colours with cell size encoding observation length."""
    view = views.exposure_view(exposures, sort_funds=sort_funds)
    return buckets.bucketed_matrix(
        view.impacts,
        bucket_values=view.observations,
        title=title,
        color_label=color_label,
        unit=" mo",
        header="Observations",
        figsize=(15, max(7, len(view.impacts) * 0.45)),
    )


def anchored_growth(
    returns: pd.DataFrame,
    *,
    columns: Sequence[str] | None = None,
    anchor: str | pd.Timestamp,
    start: str | pd.Timestamp | None = None,
    title: str = "Growth rebased to 100 at {anchor}",
) -> Figure:
    values = views.anchored_growth(returns, anchor, columns=columns, start=start)
    return draw.lines(
        values,
        title=title.format(anchor=anchor),
        ylabel="Index (100 = anchor)",
        logy=True,
    )


def drawdowns(
    returns: pd.DataFrame,
    *,
    columns: Sequence[str] | None = None,
    start: str | pd.Timestamp | None = None,
    title: str = "Drawdowns",
) -> Figure:
    values = views.drawdowns(returns, columns=columns, start=start)
    return draw.lines(
        values,
        title=title,
        ylabel="Drawdown",
        percent=True,
        figsize=(13, 5),
    )


def drawdown_heatmap(
    returns: pd.DataFrame,
    *,
    columns: Sequence[str] | None = None,
    start: str | pd.Timestamp | None = None,
    title: str = "Drawdowns",
) -> Figure:
    values = views.drawdowns(returns, columns=columns, start=start).add(1)
    norm = draw.log_norm(
        values,
        vmax=1.0,
        error="Drawdowns must exceed -100% for a log colour scale.",
    )
    return _time_heatmap(
        values,
        title=title,
        color_label="Drawdown",
        cmap="rainbow_r",
        norm=norm,
        colorbar_format=FuncFormatter(lambda value, _: f"{value - 1:.0%}"),
        colorbar_ticks=draw.log_ticks(norm),
    )


def anchored_growth_heatmap(
    returns: pd.DataFrame,
    *,
    columns: Sequence[str] | None = None,
    anchor: str | pd.Timestamp,
    start: str | pd.Timestamp | None = None,
    title: str = "Growth rebased to 100 at {anchor}",
) -> Figure:
    values = views.anchored_growth(returns, anchor, columns=columns, start=start)
    norm = draw.log_norm(
        values,
        vmax=100.0,
        error="Anchored growth must be positive for a log colour scale.",
    )
    return _time_heatmap(
        values,
        title=title.format(anchor=anchor),
        color_label="Index (100 = anchor)",
        cmap="RdYlGn_r",
        norm=norm,
        colorbar_format=FormatStrFormatter("%.0f"),
        colorbar_ticks=draw.log_ticks(norm),
    )


def annual_deviations(
    deviations: pd.DataFrame,
    *,
    tol: float,
    title: str = "Monthly-compounded minus reported annual return",
) -> Figure:
    values = deviations.T.rename(columns=str)
    labels = values.map(lambda value: f"{value:.2f}" if abs(value) > tol else "")
    fig, ax = draw.subplots(figsize=(13, 8))
    draw.heatmap(
        values,
        ax,
        title=title,
        color_label="pp",
        norm=draw.symlog_norm(values.to_numpy(dtype=float), linthresh=tol),
    )
    draw.annotate(ax, labels)
    return fig


def pc_inputs(
    group: col.FactorGroup,
    *,
    inputs: pd.DataFrame,
    scores: pd.DataFrame,
    window: int,
    start: str | pd.Timestamp | None = None,
) -> Figure:
    """Draw one asset-class group's rolling raw inputs and its PCs on one axis."""
    rolling_inputs = inputs.rolling(window, min_periods=window).sum()
    rolling_scores = scores.rolling(window, min_periods=window).sum()
    members = utils.expect(
        rolling_inputs[[factor.label for factor in col.factors_for_group(group)]],
        pd.DataFrame,
    )
    components = utils.expect(
        rolling_scores[[pc.label for pc in col.principal_components_for(group)]],
        pd.DataFrame,
    )
    figure = grouped_lines(
        (
            (members, group.cmap, (0.35, 0.65)),
            (components, "Greys", (0.45, 0.90)),
        ),
        title=f"{group.name}: {window}-month rolling log cash-excess inputs and PCs",
        ylabel=f"{window}-month rolling cash excess (log scale)",
        start=start,
    )
    draw.log_percent_ticks(figure.axes[0])
    return figure
