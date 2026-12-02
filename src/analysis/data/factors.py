from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from analysis import columns as col
from analysis import utils
from analysis.data import panels as data_panels


@dataclass(frozen=True)
class GroupPCA:
    """Full-rank PCA of uncentered log cash excess, grouped by asset class."""

    inputs: pd.DataFrame
    scores: pd.DataFrame
    weights: pd.DataFrame
    variance: pd.Series

    def construction(self, *, decimals: int = 3) -> pd.DataFrame:
        """Show each PC as weights on asset-through-cash inputs plus its cash leg."""
        table = self.weights.copy()
        table[col.CASH_WEIGHT] = -self.weights.sum(axis=1)
        table[col.VARIANCE_EXPLAINED] = self.variance
        table.index.name = col.PC
        return table.round(decimals)


def factor_panel(panels: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Rename registered factor sources to their labels on one cash-excess panel."""
    excess = panels[col.EXCESS_RETURNS]
    labels = {factor.source: factor.label for factor in col.FACTORS}
    frame = utils.expect_columns(excess, list(labels)).loc[:, list(labels)]
    return utils.expect(frame.rename(columns=labels), pd.DataFrame)


def _decompose(
    data: pd.DataFrame,
    *,
    inputs: Sequence[str],
    components: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Return uncentered scores, unit-norm weights and sum-of-squares shares."""
    sample = utils.expect_columns(data, list(inputs)).loc[:, list(inputs)].dropna()
    if len(sample) < len(inputs):
        raise ValueError("PCA needs at least as many months as inputs")

    values = sample.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("PCA inputs must be finite")
    if not np.sum(values**2) > 0:
        raise ValueError("PCA inputs need non-zero total sum of squares")

    _, singular, right = np.linalg.svd(values, full_matrices=False)
    if len(components) > len(singular):
        raise ValueError("PCA needs at least as many months as components")
    singular = singular[: len(components)]
    weights = np.asarray(right[: len(components)], dtype=float).copy()
    pivot = np.argmax(np.abs(weights), axis=1)
    flipped = weights[np.arange(len(pivot)), pivot] < 0
    weights[flipped] *= -1

    scores = values @ weights.T
    variance = pd.Series(
        singular**2 / np.sum(singular**2),
        index=list(components),
    )
    return (
        pd.DataFrame(scores, index=sample.index, columns=list(components)),
        pd.DataFrame(weights, index=list(components), columns=list(inputs)),
        variance,
    )


def group_pca(
    panels: Mapping[str, pd.DataFrame], *, end: str | pd.Timestamp
) -> GroupPCA:
    """Fully PCA each group of uncentered log geometric cash-excess returns."""
    log_excess = data_panels.log_excess(
        data_panels.through(factor_panel(panels), end)
    )

    inputs: list[pd.DataFrame] = []
    scores: list[pd.DataFrame] = []
    weights: list[pd.DataFrame] = []
    variance: list[pd.Series] = []

    for group in col.FACTOR_GROUPS:
        member_labels = [
            factor.label for factor in col.factors_for_group(group)
        ]
        group_inputs = utils.expect(log_excess[member_labels], pd.DataFrame)
        part_scores, part_weights, part_variance = _decompose(
            group_inputs,
            inputs=member_labels,
            components=[pc.label for pc in col.principal_components_for(group)],
        )
        inputs.append(group_inputs.dropna())
        scores.append(part_scores)
        weights.append(part_weights)
        variance.append(part_variance)

    return GroupPCA(
        inputs=pd.concat(inputs, axis=1, sort=False).sort_index(),
        scores=pd.concat(scores, axis=1, sort=False).sort_index(),
        weights=pd.concat(weights, axis=0),
        variance=pd.concat(variance, axis=0),
    )
