"""Raw, derived, and report labels shared across the analysis."""

from typing import NamedTuple

# Raw metadata rows
MANAGEMENT_FEE: str = "Management Fee"
NORM_MANAGEMENT_FEE: str = "Norm Management Fee"

# Raw source columns
CASH: str = "Cash"
PLENUM_CAT_INDEX: str = "Plenum CAT Bond UCITS Fund Index - Master Capital"
ILS_INDEX: str = "With Intelligence ILS Index - USD Hedged"
MSCI_ACWI_INDEX: str = "MSCI ACWI Standard (Large+Mid Cap) - Gross"
SG_TREND_INDEX: str = "SG Trend Index"
SG_CTA_INDEX: str = "SG CTA Index"

GSW_DATE: str = "Date"
GSW_ZERO_2Y: str = "SVENY02"
GSW_ZERO_3Y: str = "SVENY03"
GSW_ZERO_4Y: str = "SVENY04"
GSW_ZERO_5Y: str = "SVENY05"
GSW_ZERO_9Y: str = "SVENY09"
GSW_ZERO_10Y: str = "SVENY10"
GSW_ZERO_29Y: str = "SVENY29"
GSW_ZERO_30Y: str = "SVENY30"
GSW_ZERO_YIELDS: tuple[str, ...] = (
    GSW_ZERO_2Y,
    GSW_ZERO_3Y,
    GSW_ZERO_4Y,
    GSW_ZERO_5Y,
    GSW_ZERO_9Y,
    GSW_ZERO_10Y,
    GSW_ZERO_29Y,
    GSW_ZERO_30Y,
)

# Constructed panel columns
UST_ZERO_3Y: str = "UST Zero 3Y Return"
UST_ZERO_5Y: str = "UST Zero 5Y Return"
UST_ZERO_10Y: str = "UST Zero 10Y Return"
UST_ZERO_30Y: str = "UST Zero 30Y Return"

# Panel keys
TREASURY_ZERO_RETURNS: str = "treasury_zero_returns"
ASSET_CLASS_RETURNS: str = "asset_class_returns"
FEE_NORMALIZED: str = "fee_normalized"
CASH_EXCESS: str = "cash_excess"
TOTAL_RETURNS: str = "total_returns"
EXCESS_RETURNS: str = "excess_returns"

# Regression factor labels
PLENUM_CAT_EXCESS: str = "Plenum CAT Bond Excess"
ILS_EXCESS: str = "With Intelligence ILS Excess"
UST_3Y_EXCESS: str = "UST 3Y Excess"
UST_5Y_EXCESS: str = "UST 5Y Excess"
UST_10Y_EXCESS: str = "UST 10Y Excess"
UST_30Y_EXCESS: str = "UST 30Y Excess"
MSCI_EXCESS: str = "MSCI ACWI Excess"
SG_TREND_EXCESS: str = "SG Trend Excess"
SG_CTA_EXCESS: str = "SG CTA Excess"

class FactorGroup(NamedTuple):
    name: str
    cmap: str


CAT_ILS: FactorGroup = FactorGroup("CAT/ILS", "Blues")
UST: FactorGroup = FactorGroup("UST", "Oranges")
EQUITY: FactorGroup = FactorGroup("Equity", "Greens")
TREND: FactorGroup = FactorGroup("Trend", "Purples")


class Factor(NamedTuple):
    label: str
    source: str
    group: FactorGroup


FACTORS: tuple[Factor, ...] = (
    Factor(PLENUM_CAT_EXCESS, PLENUM_CAT_INDEX, CAT_ILS),
    Factor(ILS_EXCESS, ILS_INDEX, CAT_ILS),
    Factor(UST_3Y_EXCESS, UST_ZERO_3Y, UST),
    Factor(UST_5Y_EXCESS, UST_ZERO_5Y, UST),
    Factor(UST_10Y_EXCESS, UST_ZERO_10Y, UST),
    Factor(UST_30Y_EXCESS, UST_ZERO_30Y, UST),
    Factor(MSCI_EXCESS, MSCI_ACWI_INDEX, EQUITY),
    Factor(SG_TREND_EXCESS, SG_TREND_INDEX, TREND),
    Factor(SG_CTA_EXCESS, SG_CTA_INDEX, TREND),
)
FACTOR_SERIES: tuple[str, ...] = tuple(factor.label for factor in FACTORS)


def factors_for_group(group: FactorGroup) -> tuple[Factor, ...]:
    """Return the registered factors in one asset-class group."""
    return tuple(factor for factor in FACTORS if factor.group == group)


FACTOR_GROUPS: tuple[FactorGroup, ...] = tuple(
    dict.fromkeys(factor.group for factor in FACTORS)
)


class PrincipalComponent(NamedTuple):
    label: str
    group: FactorGroup
    rank: int


PCS: tuple[PrincipalComponent, ...] = tuple(
    PrincipalComponent(f"{group.name} PC{rank}", group, rank)
    for group in FACTOR_GROUPS
    for rank in range(1, len(factors_for_group(group)) + 1)
)
PC_SERIES: tuple[str, ...] = tuple(pc.label for pc in PCS)
CAT_PC1: PrincipalComponent = next(
    pc for pc in PCS if pc.group == CAT_ILS and pc.rank == 1
)
NON_CAT_SERIES: tuple[str, ...] = tuple(
    pc.label for pc in PCS if pc.group != CAT_ILS
)


def principal_components_for(group: FactorGroup) -> tuple[PrincipalComponent, ...]:
    """Return the registered PCs built from one asset-class group."""
    return tuple(pc for pc in PCS if pc.group == group)


# Exposure report fields
PC: str = "Principal component"
CASH_WEIGHT: str = "Cash weight"
VARIANCE_EXPLAINED: str = "Variance explained"
FUND: str = "Fund"
FACTOR: str = "Factor"
COEFFICIENT: str = "Coefficient"
FACTOR_SD: str = "Factor SD"
IMPACT_PER_SD: str = "Impact per SD (pp)"
T_STAT: str = "t"
P_VALUE: str = "p"
OBSERVATIONS: str = "Observations"
R2: str = "R2"
EXPOSURE_COLUMNS: tuple[str, ...] = (
    FUND,
    FACTOR,
    COEFFICIENT,
    FACTOR_SD,
    IMPACT_PER_SD,
    T_STAT,
    P_VALUE,
    OBSERVATIONS,
    R2,
)

# Scorecard report labels
MONTHS: str = "Months"
NET_EXCESS: str = "Net excess (pp)"
FINANCED_EXCESS: str = "Financed excess (pp)"
FINANCED_MAX_DRAWDOWN: str = "Financed max DD (pp)"
CAT_IMPACT: str = "CAT/ILS PC1 impact (pp)"
NON_CAT_IMPACT: str = "Non-CAT gross impact (pp)"
CAT_RATIO: str = "CAT ratio"
CAT_T: str = "CAT/ILS PC1 t"
DECISION: str = "Decision"
REASON: str = "Reason"
PASS: str = "Pass"
REJECT: str = "Reject"

# Raw check report labels
CHECK_YEARS: str = "years"
CHECK_MEAN: str = "mean"
CHECK_MEDIAN: str = "median"
CHECK_MEAN_ABS: str = "mean_abs"
CHECK_RMSE: str = "rmse"
CHECK_MIN: str = "min"
CHECK_MAX: str = "max"
CHECK_WORST_YEAR: str = "worst_year"
CHECK_FLAGS: str = "flags"
