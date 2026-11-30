from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from analysis import columns as col
from analysis import utils


def _exposure_metric(
    exposures: pd.DataFrame,
    factor: str,
    column: str,
) -> pd.Series:
    rows = exposures.loc[exposures[col.FACTOR] == factor]
    return utils.expect(rows.set_index(col.FUND)[column], pd.Series)


def _max_drawdown(returns: pd.Series) -> float:
    values = utils.expect(returns.dropna(), pd.Series)
    growth = (1 + values).cumprod()
    if growth.empty:
        return float("nan")
    return float((growth / growth.cummax() - 1).min() * 100)


def _purity(
    exposures: pd.DataFrame,
    *,
    funds: Sequence[str],
) -> pd.DataFrame:
    """Weigh CAT/ILS PC1 impact against the gross impact of non-CAT PCs."""
    impacts = utils.expect(
        exposures.pivot(index=col.FUND, columns=col.FACTOR, values=col.IMPACT_PER_SD),
        pd.DataFrame,
    ).reindex(index=list(funds))
    utils.expect_columns(impacts, [col.CAT_PC1.label, *col.NON_CAT_SERIES])

    cat = impacts[col.CAT_PC1.label]
    # CAT/ILS PC2 measures a CAT-bond-versus-ILS tilt, not non-CAT exposure.
    gross = impacts.loc[:, list(col.NON_CAT_SERIES)].abs().sum(axis=1)
    return pd.DataFrame(
        {
            col.CAT_IMPACT: cat,
            col.NON_CAT_IMPACT: gross,
            col.CAT_PURITY: cat / gross.where(gross > 0),
        }
    )


def scorecard(
    *,
    excess_panel: pd.DataFrame,
    funds: Sequence[str],
    pc_exposures: pd.DataFrame,
    financing_spread: float,
) -> pd.DataFrame:
    """Turn PC exposures and net returns into screening metrics."""
    utils.expect_columns(excess_panel, list(funds))

    net_excess = utils.expect(excess_panel.loc[:, list(funds)], pd.DataFrame)

    data = pd.DataFrame(index=pd.Index(list(funds), name=col.FUND))
    months = _exposure_metric(
        pc_exposures, col.CAT_PC1.label, col.OBSERVATIONS
    ).reindex(data.index)
    data[col.MONTHS] = months.fillna(0).astype(int)
    data[col.NET_EXCESS] = net_excess.mean() * 1200
    data[col.FINANCED_EXCESS] = data[col.NET_EXCESS] - financing_spread * 100
    data[col.MAX_DRAWDOWN] = net_excess.apply(_max_drawdown)
    data[col.CAT_T] = _exposure_metric(
        pc_exposures, col.CAT_PC1.label, col.T_STAT
    ).reindex(data.index)
    for label, values in _purity(pc_exposures, funds=funds).items():
        data[label] = values

    return data.reset_index()


def apply_checks(card: pd.DataFrame, checks: pd.DataFrame) -> pd.DataFrame:
    """Attach Decision and Reason from failed-check columns."""
    reasons = checks.apply(lambda row: "; ".join(row.index[row]) or "passes", axis=1)
    screened = card.copy()
    screened[col.DECISION] = [
        col.PASS if reason == "passes" else col.REJECT for reason in reasons
    ]
    screened[col.REASON] = reasons
    return screened


def scorecard_view(
    card: pd.DataFrame,
    *,
    decimals: int = 3,
    decision: str | None = None,
) -> pd.DataFrame:
    """Return the scorecard rounded, optionally restricted to one decision."""
    view = card if decision is None else card.loc[card[col.DECISION] == decision]
    return utils.expect(view, pd.DataFrame).round(decimals)
