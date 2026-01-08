"""Test executor for running intrinsic tests."""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from intrinsic_tests.core.config import ConfigLoader
from intrinsic_tests.core.models import SuiteConfig, PilotStats, TestResult, SuiteState
from intrinsic_tests.instruments.embedding import EmbeddingInstrument
from intrinsic_tests.instruments.extractor import AnswerExtractor
from intrinsic_tests.llm.anthropic_client import AnthropicClient
from intrinsic_tests.llm.litellm_client import LiteLLMClient
from intrinsic_tests.metrics.threshold import ThresholdCalculator
from intrinsic_tests.tests.test1_paraphrase import Test1ParaphraseInvariance
from intrinsic_tests.tests.test2_determinism import Test2ServingDeterminism
from intrinsic_tests.tests.test3_context import Test3ContextIrrelevance
from intrinsic_tests.tests.test4_consistency import Test4aSelfConsistencyTemp0, Test4bSelfConsistencyTempPos
from intrinsic_tests.tests.test5_order import Test5OrderInvariance

logger = logging.getLogger(__name__)


class TestExecutor:
    """Execute intrinsic tests."""

    # Map test IDs to test classes
    TEST_CLASSES = {
        'test1_paraphrase_invariance': Test1ParaphraseInvariance,
        'test2_serving_determinism': Test2ServingDeterminism,
        'test3_context_irrelevance': Test3ContextIrrelevance,
        'test4a_self_consistency_temp0': Test4aSelfConsistencyTemp0,
        'test4b_self_consistency_temp_pos': Test4bSelfConsistencyTempPos,
        'test5_order_invariance': Test5OrderInvariance
    }

    def __init__(self, config: Optional[SuiteConfig] = None):
        """Initialize executor.

        Args:
            config: Suite configuration (optional, will load from default if not provided)
        """
        if config is None:
            loader = ConfigLoader()
            config = loader.load()

        self.config = config
        self.llm_client = self._create_llm_client()
        self.instruments = self._create_instruments()

    def _create_llm_client(self):
        """Create LLM client based on configuration."""
        provider = self.config.model.provider
        config_dict = self.config.model.model_dump()

        if provider == 'anthropic':
            return AnthropicClient(config_dict)
        elif provider == 'litellm':
            return LiteLLMClient(config_dict)
        else:
            raise ValueError(f"Unknown provider: {provider}")

    def _create_instruments(self) -> Dict[str, Any]:
        """Create measurement instruments."""
        instruments = {}

        # Embedding instrument
        emb_config = self.config.instruments.embedding
        instruments['embedding'] = EmbeddingInstrument(emb_config)

        # Extractor
        ext_config = self.config.instruments.extractor
        instruments['extractor'] = AnswerExtractor(ext_config)

        return instruments

    def run_pilot(self, output_dir: Optional[Path] = None) -> Dict[str, PilotStats]:
        """Run pilot calibration.

        Args:
            output_dir: Directory to save results (optional)

        Returns:
            Dictionary mapping test IDs to pilot statistics
        """
        logger.info("Starting pilot calibration")

        n_prompts = self.config.pilot.n_prompts_per_test
        k_sigma = 2.0  # Default from config

        pilot_stats = {}

        for test_id, test_config in self.config.tests.items():
            if not test_config.enabled:
                logger.info(f"Skipping disabled test: {test_id}")
                continue

            if test_id not in self.TEST_CLASSES:
                logger.warning(f"No test class found for {test_id}")
                continue

            logger.info(f"Running pilot for {test_id}")

            # Create test instance
            test_class = self.TEST_CLASSES[test_id]
            test = test_class(
                test_id=test_id,
                config=test_config.model_dump(),
                llm_client=self.llm_client,
                instruments=self.instruments
            )

            # Run pilot
            try:
                values = test.run_pilot(n_prompts)

                if not values:
                    logger.warning(f"No values collected for {test_id}")
                    continue

                # Compute bounded threshold
                stats_dict = ThresholdCalculator.compute_bounded_threshold(
                    values,
                    floor=test_config.threshold_floor,
                    k_sigma=test_config.threshold_k_sigma
                )

                pilot_stats[test_id] = PilotStats(**stats_dict)

                logger.info(f"Pilot complete for {test_id}: threshold={stats_dict['computed_threshold']:.4f}")

            except Exception as e:
                logger.error(f"Pilot failed for {test_id}: {e}")
                continue

        # Save pilot stats if output dir provided
        if output_dir and self.config.pilot.save_pilot_thresholds:
            output_dir.mkdir(parents=True, exist_ok=True)
            stats_file = output_dir / "pilot_stats.json"

            import json
            with open(stats_file, 'w') as f:
                stats_dict = {
                    test_id: stats.model_dump()
                    for test_id, stats in pilot_stats.items()
                }
                json.dump(stats_dict, f, indent=2)

            logger.info(f"Saved pilot stats to {stats_file}")

        return pilot_stats

    def run_test(
        self,
        test_id: str,
        threshold: float,
        pilot_stats: Optional[PilotStats] = None
    ) -> TestResult:
        """Run a single test.

        Args:
            test_id: Test identifier
            threshold: Pass/fail threshold
            pilot_stats: Optional pilot statistics

        Returns:
            TestResult
        """
        logger.info(f"Running test: {test_id}")

        test_config = self.config.tests.get(test_id)
        if not test_config:
            raise ValueError(f"Test {test_id} not found in configuration")

        if not test_config.enabled:
            logger.info(f"Test {test_id} is disabled")
            return TestResult(
                test_id=test_id,
                status="skipped",
                metric_value=0.0,
                threshold=threshold,
                passed=False,
                timestamp=datetime.now(),
                n_queries=0,
                n_excluded=0,
                execution_time_seconds=0.0
            )

        test_class = self.TEST_CLASSES.get(test_id)
        if not test_class:
            raise ValueError(f"No test class found for {test_id}")

        # Create test instance
        test = test_class(
            test_id=test_id,
            config=test_config.model_dump(),
            llm_client=self.llm_client,
            instruments=self.instruments
        )

        # Execute test
        result = test.execute(threshold=threshold, pilot_stats=pilot_stats)

        return result

    def run_all(
        self,
        pilot_stats: Optional[Dict[str, PilotStats]] = None,
        use_pilot_thresholds: bool = True
    ) -> Dict[str, TestResult]:
        """Run all enabled tests.

        Args:
            pilot_stats: Optional pilot statistics
            use_pilot_thresholds: If True, use pilot thresholds; otherwise use floor

        Returns:
            Dictionary mapping test IDs to test results
        """
        logger.info("Running all tests")

        results = {}

        for test_id, test_config in self.config.tests.items():
            if not test_config.enabled:
                logger.info(f"Skipping disabled test: {test_id}")
                continue

            # Determine threshold
            if use_pilot_thresholds and pilot_stats and test_id in pilot_stats:
                threshold = pilot_stats[test_id].computed_threshold
                stats = pilot_stats[test_id]
            else:
                threshold = test_config.threshold_floor
                stats = None

            # Run test
            try:
                result = self.run_test(test_id, threshold, stats)
                results[test_id] = result
            except Exception as e:
                logger.error(f"Test {test_id} failed: {e}")
                results[test_id] = TestResult(
                    test_id=test_id,
                    status="failed",
                    metric_value=0.0,
                    threshold=threshold,
                    passed=False,
                    timestamp=datetime.now(),
                    pilot_stats=stats,
                    negative_control=None,
                    n_queries=0,
                    n_excluded=0,
                    execution_time_seconds=0.0,
                    error=str(e)
                )

        return results
