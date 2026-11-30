from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd

from analysis import columns as col
from analysis import utils

class ExposureView(NamedTuple):
    impacts: pd.DataFrame
    observations: pd.DataFrame


def window(
    returns: pd.DataFrame,
    columns: Sequence[str] | None,
    start: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    data = returns.sort_index()
    if columns is not None:
        data = data.loc[:, columns]
    if start is not None:
        data = data.loc[pd.Timestamp(start) :]
    return data


def correlation_view(
    frame: pd.DataFrame,
    *,
    rows: Sequence[str],
    columns: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = frame.loc[:, list(columns)]
    names = list(rows)
    values = pd.DataFrame(
        {name: data.corrwith(frame[name], axis=0) for name in names}
    ).T.reindex(index=names, columns=list(columns))
    overlap_counts = pd.DataFrame(
        {
            name: data.notna().mul(frame[name].notna(), axis=0).sum()
            for name in names
        }
    ).T.reindex(index=names, columns=list(columns))
    if values.empty:
        raise ValueError("No correlations available.")
    return values, overlap_counts


def exposure_view(
    exposures: pd.DataFrame,
    *,
    sort_funds: bool,
) -> ExposureView:
    utils.expect_columns(
        exposures,
        (col.FUND, col.FACTOR, col.IMPACT_PER_SD, col.OBSERVATIONS),
    )
    if exposures.empty:
        raise ValueError("No factor exposures available for the heatmap.")

    factors = [str(name) for name in dict.fromkeys(exposures[col.FACTOR])]
    impacts = exposures.pivot(
        index=col.FUND, columns=col.FACTOR, values=col.IMPACT_PER_SD
    ).reindex(columns=factors)
    observations = exposures.pivot(
        index=col.FUND, columns=col.FACTOR, values=col.OBSERVATIONS
    ).reindex(columns=factors)

    if sort_funds:
        strength = impacts.abs().max(axis=1)
        order = strength.sort_values(ascending=False, kind="stable").index
        impacts = impacts.loc[order]
        observations = observations.loc[order]

    return ExposureView(impacts, observations)


def anchored_growth(
    returns: pd.DataFrame,
    anchor: str | pd.Timestamp,
    *,
    columns: Sequence[str] | None = None,
    start: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    data = window(returns, columns)
    anchor_date = utils.expect(
        pd.Timestamp(anchor) + pd.offsets.MonthEnd(0), pd.Timestamp
    )
    series: dict[str, pd.Series] = {}
    for name in data.columns:
        values = data[name].dropna()
        if values.empty or anchor_date not in values.index:
            series[name] = pd.Series(index=[anchor_date], dtype=float, name=name)
            continue
        growth = (1 + values).cumprod()
        series[name] = (100 / growth.loc[anchor_date] * growth).rename(name)
    frame = pd.DataFrame(series).sort_index()
    if start is not None:
        # Slice after anchoring so this window never removes the anchor.
        frame = frame.loc[pd.Timestamp(start) :]
    frame = frame.dropna(axis=1, how="all")
    if frame.empty:
        raise ValueError("No anchored growth data available.")
    return frame


def drawdowns(
    returns: pd.DataFrame,
    *,
    columns: Sequence[str] | None = None,
    start: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    data = window(returns, columns, start).dropna(axis=1, how="all")
    if data.empty:
        raise ValueError("No drawdown data available.")
    growth = (1 + data).cumprod()
    return growth.div(growth.cummax()).sub(1)


def rolling_returns(
    returns: pd.DataFrame,
    *,
    window_months: int,
    columns: Sequence[str] | None = None,
    start: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    data = window(returns, columns, start)
    values = (
        (1 + data)
        .rolling(window_months, min_periods=window_months)
        .apply(np.prod, raw=True)
        .sub(1)
    )
    result = utils.expect(values.dropna(axis=1, how="all"), pd.DataFrame)
    if result.empty:
        raise ValueError("No rolling return data available.")
    return result
