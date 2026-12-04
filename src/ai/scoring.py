"""Deterministic composition of model axis scores into a 0-10 total.

The model only answers "how much of this axis does the item have"; all
arithmetic, type routing and rounding lives here so it can be tuned and
tested without spending tokens.
"""

from typing import Dict, Optional

from ..models import SCORING_AXES
from ..processing.profiles import ScoringConfig


def resolve_weights(content_type: Optional[str], scoring: ScoringConfig) -> Dict[str, float]:
    """Return the weight vector for ``content_type``, falling back to the default."""
    if content_type and content_type in scoring.type_weights:
        return scoring.type_weights[content_type]
    return scoring.type_weights[scoring.default_type]


def weighted_score(
    axes: Dict[str, int],
    content_type: Optional[str],
    scoring: ScoringConfig,
) -> float:
    """Compose axis scores into a 0-10 score.

    Axes are 0-10; weights are relative (their sum need not be 10), so the raw
    weighted sum is normalised by the total weight. Unknown axes are ignored,
    and axes missing from the response count as 0.
    """
    weights = resolve_weights(content_type, scoring)
    total = sum(weights.values())
    if total <= 0:
        return 0.0
    raw = sum(axes.get(axis, 0) * weight for axis, weight in weights.items())
    return round(max(0.0, min(10.0, raw / total)), 2)


def complete_axes(axes: Dict[str, int]) -> Dict[str, int]:
    """Fill any missing canonical axis with 0 so downstream code is total."""
    return {axis: axes.get(axis, 0) for axis in SCORING_AXES}
