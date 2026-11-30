from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.linear_model import RegressionResultsWrapper

from analysis import columns as col
from analysis import utils
from analysis.data import factors as data_factors
from analysis.data import panels as data_panels

type _Fit = tuple[pd.DataFrame, RegressionResultsWrapper]

MAXLAGS: int = 3


@dataclass(frozen=True)
class PCStudy:
    pca: data_factors.GroupPCA
    sd: pd.Series
    exposures: pd.DataFrame


def _through(frame: pd.DataFrame, end: str | pd.Timestamp | None) -> pd.DataFrame:
    data = frame.sort_index()
    if end is None:
        return data
    cutoff = pd.Timestamp(end) + pd.offsets.MonthEnd(0)
    return data.loc[data.index <= cutoff]


def factor_sds(
    frame: pd.DataFrame,
    factors: Sequence[str],
) -> pd.Series:
    """Factor volatilities on one common sample, used for all exposure scales."""
    utils.expect_columns(frame, list(factors))
    data = frame[list(factors)].dropna()
    sds = utils.expect(data.std(ddof=1), pd.Series)
    finite = utils.expect(np.isfinite(sds), pd.Series)
    invalid = utils.expect(sds[sds.isna() | ~finite | (sds <= 0)], pd.Series)
    if not invalid.empty:
        raise ValueError(f"No variation in factors: {list(invalid.index)}")
    return sds


def _fit(
    frame: pd.DataFrame,
    *,
    name: str,
    factors: Sequence[str],
    min_obs: int,
) -> _Fit | None:
    columns = [name, *factors]
    sample = utils.expect(frame[columns].dropna(), pd.DataFrame)
    if len(sample) < max(min_obs, len(columns) + 1):
        return None

    result = sm.OLS(
        sample[name],
        sm.add_constant(sample[list(factors)]),
    ).fit(cov_type="HAC", cov_kwds={"maxlags": MAXLAGS})
    return sample, result


def _exposure_rows(
    frame: pd.DataFrame,
    *,
    funds: Sequence[str],
    factors: Sequence[str],
    sd: pd.Series,
    min_obs: int,
) -> list[dict[str, object]]:
    utils.expect_columns(frame, [*funds, *factors])
    missing_sd = [factor for factor in factors if factor not in sd.index]
    if missing_sd:
        raise ValueError(f"Missing factor SDs: {missing_sd}")

    rows: list[dict[str, object]] = []
    for fund in funds:
        fit = _fit(frame, name=fund, factors=factors, min_obs=min_obs)
        if fit is None:
            continue
        _, result = fit
        observations = int(
            utils.as_float(result.nobs, label=f"{col.OBSERVATIONS} for {fund}")
        )
        r2 = utils.as_float(result.rsquared, label=f"{col.R2} for {fund}")

        for factor in factors:
            coefficient = utils.as_float(
                result.params[factor], label=f"Beta {factor} for {fund}"
            )
            factor_sd = utils.as_float(sd.loc[factor], label=f"SD {factor}")
            rows.append(
                {
                    col.FUND: fund,
                    col.FACTOR: factor,
                    col.COEFFICIENT: coefficient,
                    col.FACTOR_SD: factor_sd,
                    col.IMPACT_PER_SD: coefficient * factor_sd * 100,
                    col.T_STAT: utils.as_float(
                        result.tvalues[factor], label=f"t {factor} for {fund}"
                    ),
                    col.P_VALUE: utils.as_float(
                        result.pvalues[factor], label=f"p {factor} for {fund}"
                    ),
                    col.OBSERVATIONS: observations,
                    col.R2: r2,
                }
            )

    return rows


def pc_exposures(
    frame: pd.DataFrame,
    *,
    funds: Sequence[str],
    factors: Sequence[str],
    sd: pd.Series,
    min_obs: int,
) -> pd.DataFrame:
    """Log-space fund regressions on PCs, with no cash regressor."""
    if col.CASH in factors:
        raise ValueError(f"{col.CASH!r} is already inside each cash-excess input")
    rows = _exposure_rows(
        frame,
        funds=funds,
        factors=factors,
        sd=sd,
        min_obs=min_obs,
    )
    return pd.DataFrame(rows, columns=list(col.EXPOSURE_COLUMNS))


def pc_study(
    panels: Mapping[str, pd.DataFrame],
    funds: Sequence[str],
    *,
    anchor: str,
    min_obs: int,
) -> PCStudy:
    """Build group PCs through anchor and regress fund log cash excess on them."""
    pca = data_factors.group_pca(panels)
    log_funds = data_panels.log_excess(panels[col.CASH_EXCESS][list(funds)])
    sample = _through(log_funds.join(pca.scores, how="inner"), anchor)
    sd = factor_sds(sample, col.PC_SERIES)
    exposures = pc_exposures(
        sample,
        funds=funds,
        factors=col.PC_SERIES,
        sd=sd,
        min_obs=min_obs,
    )
    return PCStudy(pca, sd, exposures)


def exposure_table(
    exposures: pd.DataFrame,
    values: Sequence[str],
    *,
    decimals: int = 3,
    sort_by: str | None = None,
    ascending: bool = True,
) -> pd.DataFrame:
    """Return exposure values as a fund-by-factor presentation table."""
    table = utils.expect(
        exposures.pivot(index=col.FUND, columns=col.FACTOR, values=values[0]),
        pd.DataFrame,
    )
    for value in values[1:]:
        part = exposures.pivot(index=col.FUND, columns=col.FACTOR, values=value)
        table = table.join(part.add_suffix(f" {value}"))
    if sort_by is not None:
        table = table.sort_values(sort_by, ascending=ascending)
    return table.round(decimals)
