from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.linear_model import RegressionResultsWrapper

from analysis import columns as col
from analysis import utils
from analysis.data import panels as data_panels

MAXLAGS: int = 3


def fund_sample(
    scores: pd.DataFrame,
    excess: pd.DataFrame,
    *,
    funds: Sequence[str],
    anchor: str,
) -> pd.DataFrame:
    """Fund log cash excess joined with PC scores, through the anchor."""
    log_funds = data_panels.log_excess(
        utils.expect(excess[list(funds)], pd.DataFrame)
    )
    return data_panels.through(log_funds.join(scores, how="inner"), anchor)


def usable_months(
    scores: pd.DataFrame,
    excess: pd.DataFrame,
    *,
    funds: Sequence[str],
    anchor: str,
) -> pd.Series:
    """Count each fund's months with every PC present, through the anchor."""
    sample = fund_sample(scores, excess, funds=funds, anchor=anchor)
    complete = sample[list(scores.columns)].notna().all(axis=1)
    months = sample[list(funds)].notna().mul(complete, axis="index").sum()
    return utils.expect(months.rename(col.MONTHS), pd.Series)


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
) -> RegressionResultsWrapper | None:
    columns = [name, *factors]
    sample = utils.expect(frame[columns].dropna(), pd.DataFrame)
    if len(sample) < max(min_obs, len(columns) + 1):
        return None

    result = sm.OLS(
        sample[name],
        sm.add_constant(sample[list(factors)]),
    ).fit(cov_type="HAC", cov_kwds={"maxlags": MAXLAGS})
    return result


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
        result = _fit(frame, name=fund, factors=factors, min_obs=min_obs)
        if result is None:
            continue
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
    scores: pd.DataFrame,
    excess: pd.DataFrame,
    *,
    sd: pd.Series,
    funds: Sequence[str],
    anchor: str,
    min_obs: int,
) -> pd.DataFrame:
    """Log-space fund regressions on retained PC scores, with no cash regressor."""
    factors = list(scores.columns)
    if col.CASH in factors:
        raise ValueError(f"{col.CASH!r} is already inside each cash-excess input")

    sample = fund_sample(scores, excess, funds=funds, anchor=anchor)
    rows = _exposure_rows(
        sample,
        funds=funds,
        factors=factors,
        sd=sd,
        min_obs=min_obs,
    )
    return pd.DataFrame(rows, columns=list(col.EXPOSURE_COLUMNS))


def exposure_table(
    exposures: pd.DataFrame,
    values: Sequence[str],
    *,
    decimals: int = 3,
    sort_by: str | None = None,
    ascending: bool = True,
) -> pd.DataFrame:
    """Return exposure values as a fund-by-factor table in first-seen factor order."""
    factors = exposures[col.FACTOR].drop_duplicates().tolist()
    table = utils.expect(
        exposures.pivot(
            index=col.FUND, columns=col.FACTOR, values=values[0]
        ).reindex(columns=factors),
        pd.DataFrame,
    )
    for value in values[1:]:
        part = exposures.pivot(
            index=col.FUND, columns=col.FACTOR, values=value
        ).reindex(columns=factors)
        table = table.join(part.add_suffix(f" {value}"))
    if sort_by is not None:
        table = table.sort_values(sort_by, ascending=ascending)
    return table.round(decimals)
