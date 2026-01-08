"""Base class for intrinsic tests."""

import logging
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from intrinsic_tests.core.models import TestResult, NegativeControlResult, PilotStats
from intrinsic_tests.instruments.base import Instrument
from intrinsic_tests.llm.base import LLMClient

logger = logging.getLogger(__name__)


class BaseTest(ABC):
    """Abstract base class for intrinsic tests."""

    def __init__(
        self,
        test_id: str,
        config: Dict[str, Any],
        llm_client: LLMClient,
        instruments: Dict[str, Instrument]
    ):
        """Initialize test.

        Args:
            test_id: Unique test identifier
            config: Test configuration
            llm_client: LLM client for queries
            instruments: Dictionary of measurement instruments
        """
        self.test_id = test_id
        self.config = config
        self.llm = llm_client
        self.instruments = instruments

    @abstractmethod
    def run_main_test(self) -> Tuple[float, int, int]:
        """Run main test.

        Returns:
            (metric_value, n_queries, n_excluded)
        """
        pass

    @abstractmethod
    def run_negative_control(self) -> NegativeControlResult:
        """Run negative control.

        Returns:
            NegativeControlResult
        """
        pass

    @abstractmethod
    def run_pilot(self, n_prompts: int) -> List[float]:
        """Run pilot calibration.

        Args:
            n_prompts: Number of prompts to use for pilot

        Returns:
            List of metric values
        """
        pass

    def execute(
        self,
        threshold: float,
        pilot_stats: Optional[PilotStats] = None
    ) -> TestResult:
        """Execute complete test (main + negative control).

        Args:
            threshold: Pass/fail threshold
            pilot_stats: Optional pilot statistics

        Returns:
            TestResult
        """
        logger.info(f"Executing test: {self.test_id}")
        start_time = datetime.now()

        try:
            # Run main test
            metric_value, n_queries, n_excluded = self.run_main_test()

            # Check pass/fail
            passed = metric_value >= threshold

            # Run negative control
            negative_control = self.run_negative_control()

            execution_time = (datetime.now() - start_time).total_seconds()

            result = TestResult(
                test_id=self.test_id,
                status="completed",
                metric_value=metric_value,
                threshold=threshold,
                passed=passed,
                timestamp=datetime.now(),
                pilot_stats=pilot_stats,
                negative_control=negative_control,
                n_queries=n_queries,
                n_excluded=n_excluded,
                execution_time_seconds=execution_time
            )

            logger.info(
                f"Test {self.test_id} completed: "
                f"metric={metric_value:.4f}, threshold={threshold:.4f}, "
                f"passed={passed}"
            )

            return result

        except Exception as e:
            logger.error(f"Test {self.test_id} failed: {e}")
            execution_time = (datetime.now() - start_time).total_seconds()

            return TestResult(
                test_id=self.test_id,
                status="failed",
                metric_value=0.0,
                threshold=threshold,
                passed=False,
                timestamp=datetime.now(),
                pilot_stats=pilot_stats,
                negative_control=None,
                n_queries=0,
                n_excluded=0,
                execution_time_seconds=execution_time,
                error=str(e)
            )
