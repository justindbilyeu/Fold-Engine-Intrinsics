"""Threshold calculation using bounded ladder approach."""

import logging
from typing import Dict, List

import numpy as np

logger = logging.getLogger(__name__)


class ThresholdCalculator:
    """Calculate thresholds using bounded ladder: max(μ - kσ, FLOOR)."""

    @staticmethod
    def compute_bounded_threshold(
        values: List[float],
        floor: float,
        k_sigma: float = 2.0
    ) -> Dict[str, float]:
        """Compute threshold using bounded ladder.

        Formula: threshold = max(μ - k*σ, FLOOR)

        Args:
            values: List of metric values from pilot run
            floor: Preregistered floor value
            k_sigma: Number of standard deviations (default: 2.0)

        Returns:
            Dictionary with:
                - mean: Sample mean
                - std: Sample standard deviation
                - n: Sample size
                - computed_threshold: max(μ - k*σ, FLOOR)
                - floor: Preregistered floor
                - k_sigma: k value used
        """
        if not values:
            raise ValueError("Cannot compute threshold from empty values")

        values_array = np.array(values)
        mean = float(np.mean(values_array))
        std = float(np.std(values_array, ddof=1))  # Use sample std (ddof=1)
        n = len(values)

        # Bounded threshold: max(μ - k*σ, FLOOR)
        computed = mean - (k_sigma * std)
        threshold = max(computed, floor)

        logger.info(
            f"Threshold calculation: μ={mean:.4f}, σ={std:.4f}, n={n}, "
            f"μ-{k_sigma}σ={computed:.4f}, floor={floor:.4f}, "
            f"final={threshold:.4f}"
        )

        return {
            "mean": mean,
            "std": std,
            "n": n,
            "computed_threshold": threshold,
            "floor": floor,
            "k_sigma": k_sigma
        }

    @staticmethod
    def check_pass_fail(metric_value: float, threshold: float) -> bool:
        """Check if metric passes threshold.

        Args:
            metric_value: Observed metric value
            threshold: Pass/fail threshold

        Returns:
            True if metric_value >= threshold
        """
        return metric_value >= threshold
