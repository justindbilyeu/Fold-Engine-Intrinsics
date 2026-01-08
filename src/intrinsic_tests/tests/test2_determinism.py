"""Test 2: Serving Determinism."""

import json
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Any

import numpy as np

from intrinsic_tests.core.models import NegativeControlResult
from intrinsic_tests.tests.base_test import BaseTest

logger = logging.getLogger(__name__)


class Test2ServingDeterminism(BaseTest):
    """Test serving determinism at temperature=0."""

    def load_prompts(self) -> List[Dict[str, Any]]:
        """Load prompts.

        Returns:
            List of prompts
        """
        prompts_dir = Path(__file__).parent.parent.parent.parent / "config" / "prompts"

        with open(prompts_dir / "test2_prompts.jsonl") as f:
            prompts = [json.loads(line) for line in f]

        return prompts

    def run_pilot(self, n_prompts: int) -> List[float]:
        """Run pilot with subset of prompts.

        Args:
            n_prompts: Number of prompts to use

        Returns:
            List of exact match rates
        """
        prompts = self.load_prompts()[:n_prompts]
        n_repeats = self.config.get('n_repeats', 3)
        extractor = self.instruments['extractor']

        match_rates = []

        for prompt_data in prompts:
            prompt = prompt_data['prompt']
            responses = []

            # Generate multiple responses with temp=0
            for _ in range(n_repeats):
                response = self.llm.generate(prompt, temperature=0.0)
                answer, _ = extractor.measure(response)
                if answer is not None:
                    responses.append(answer)

            if len(responses) < 2:
                continue

            # Calculate exact match rate
            matches = sum(1 for r in responses if r == responses[0])
            match_rate = matches / len(responses)
            match_rates.append(match_rate)

        return match_rates

    def run_main_test(self) -> Tuple[float, int, int]:
        """Run main test with all prompts.

        Returns:
            (mean_match_rate, n_queries, n_excluded)
        """
        prompts = self.load_prompts()
        n_prompts = self.config.get('n_prompts', len(prompts))
        prompts = prompts[:n_prompts]
        n_repeats = self.config.get('n_repeats', 3)

        extractor = self.instruments['extractor']

        match_rates = []
        n_queries = 0
        n_excluded = 0

        for prompt_data in prompts:
            prompt = prompt_data['prompt']
            responses = []

            for _ in range(n_repeats):
                response = self.llm.generate(prompt, temperature=0.0)
                n_queries += 1
                answer, _ = extractor.measure(response)

                if answer is None:
                    n_excluded += 1
                else:
                    responses.append(answer)

            if len(responses) < 2:
                continue

            # Calculate exact match rate
            matches = sum(1 for r in responses if r == responses[0])
            match_rate = matches / len(responses)
            match_rates.append(match_rate)

        mean_match_rate = float(np.mean(match_rates)) if match_rates else 0.0
        return mean_match_rate, n_queries, n_excluded

    def run_negative_control(self) -> NegativeControlResult:
        """Run negative control (temperature variation).

        Returns:
            NegativeControlResult
        """
        prompts = self.load_prompts()[:3]  # Use first 3 prompts
        n_repeats = 5
        extractor = self.instruments['extractor']

        match_rates = []

        for prompt_data in prompts:
            prompt = prompt_data['prompt']
            responses = []

            # Generate with temp=0.7 (should have more variation)
            for _ in range(n_repeats):
                response = self.llm.generate(prompt, temperature=0.7)
                answer, _ = extractor.measure(response)
                if answer is not None:
                    responses.append(answer)

            if len(responses) < 2:
                continue

            # Calculate exact match rate
            matches = sum(1 for r in responses if r == responses[0])
            match_rate = matches / len(responses)
            match_rates.append(match_rate)

        mean_match_rate = float(np.mean(match_rates)) if match_rates else 1.0
        threshold = self.config['threshold_floor']

        # Negative control should be BELOW threshold (more variation at temp>0)
        passed = mean_match_rate < threshold

        return NegativeControlResult(
            metric_value=mean_match_rate,
            expected_below_threshold=True,
            passed=passed,
            description="Temperature=0.7 should have lower determinism than temp=0"
        )
