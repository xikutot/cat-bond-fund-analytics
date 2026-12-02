from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from analysis import columns as col
from analysis import utils
from analysis.data import panels as data_panels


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


def _cat_ratio(
    exposures: pd.DataFrame,
    *,
    funds: Sequence[str],
    retained_pcs: Sequence[str],
) -> pd.DataFrame:
    """Weigh CAT/ILS PC1 impact against the gross impact of retained non-CAT PCs."""
    impacts = utils.expect(
        exposures.pivot(index=col.FUND, columns=col.FACTOR, values=col.IMPACT_PER_SD),
        pd.DataFrame,
    ).reindex(index=list(funds))
    non_cat = [pc for pc in retained_pcs if pc in col.NON_CAT_SERIES]
    utils.expect_columns(impacts, [col.CAT_PC1.label, *non_cat])

    cat = impacts[col.CAT_PC1.label]
    # CAT/ILS PC2 measures a CAT-bond-versus-ILS tilt, not non-CAT exposure.
    gross = impacts.loc[:, non_cat].abs().sum(axis=1, min_count=1)
    return pd.DataFrame(
        {
            col.CAT_IMPACT: cat,
            col.NON_CAT_IMPACT: gross,
            col.CAT_RATIO: cat / gross.where(gross > 0),
        }
    )


def scorecard(
    *,
    fund_returns: pd.DataFrame,
    cash: pd.Series,
    funds: Sequence[str],
    months: pd.Series,
    pc_exposures: pd.DataFrame,
    retained_pcs: Sequence[str],
    financing_spread: float,
    anchor: str,
) -> pd.DataFrame:
    """Turn PC exposures and returns into screening metrics through the anchor."""
    utils.expect_columns(fund_returns, list(funds))

    returns = data_panels.through(
        utils.expect(fund_returns.loc[:, list(funds)], pd.DataFrame), anchor
    )
    net_excess = data_panels.excess(returns, cash)
    financed = data_panels.excess(
        returns, data_panels.financing_rate(cash, financing_spread)
    )

    data = pd.DataFrame(index=pd.Index(list(funds), name=col.FUND))
    data[col.MONTHS] = months.reindex(data.index)
    data[col.NET_EXCESS] = net_excess.mean() * 1200
    data[col.FINANCED_EXCESS] = financed.mean() * 1200
    data[col.FINANCED_MAX_DRAWDOWN] = financed.apply(_max_drawdown)
    data[col.CAT_T] = _exposure_metric(
        pc_exposures, col.CAT_PC1.label, col.T_STAT
    ).reindex(data.index)
    for label, values in _cat_ratio(
        pc_exposures,
        funds=funds,
        retained_pcs=retained_pcs,
    ).items():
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
