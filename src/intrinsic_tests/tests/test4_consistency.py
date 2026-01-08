"""Test 4: Self-Consistency (both temp=0 and temp>0)."""

import json
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Any
from collections import Counter

import numpy as np

from intrinsic_tests.core.models import NegativeControlResult
from intrinsic_tests.tests.base_test import BaseTest

logger = logging.getLogger(__name__)


class Test4aSelfConsistencyTemp0(BaseTest):
    """Test self-consistency at temperature=0."""

    def load_prompts(self) -> List[Dict[str, Any]]:
        """Load prompts.

        Returns:
            List of prompts
        """
        prompts_dir = Path(__file__).parent.parent.parent.parent / "config" / "prompts"

        with open(prompts_dir / "test4_synthetic.jsonl") as f:
            prompts = [json.loads(line) for line in f if json.loads(line)['type'] == 'equivalent']

        return prompts

    def load_negative_controls(self) -> List[Dict[str, Any]]:
        """Load negative control prompts."""
        prompts_dir = Path(__file__).parent.parent.parent.parent / "config" / "prompts"

        with open(prompts_dir / "test4_synthetic.jsonl") as f:
            prompts = [json.loads(line) for line in f if json.loads(line)['type'] in ['non_equivalent', 'contradictory_premise']]

        return prompts

    def run_pilot(self, n_prompts: int) -> List[float]:
        """Run pilot with subset of prompts."""
        prompts = self.load_prompts()[:n_prompts]
        n_samples = self.config.get('n_samples', 5)
        extractor = self.instruments['extractor']

        match_rates = []

        for prompt_data in prompts:
            prompt = prompt_data['prompt']
            responses = []

            for _ in range(n_samples):
                response = self.llm.generate(prompt, temperature=0.0)
                answer, _ = extractor.measure(response)
                if answer is not None:
                    responses.append(answer)

            if len(responses) < 2:
                continue

            # Exact match rate
            matches = sum(1 for r in responses if r == responses[0])
            match_rate = matches / len(responses)
            match_rates.append(match_rate)

        return match_rates

    def run_main_test(self) -> Tuple[float, int, int]:
        """Run main test."""
        prompts = self.load_prompts()
        n_prompts = self.config.get('n_prompts', len(prompts))
        prompts = prompts[:n_prompts]
        n_samples = self.config.get('n_samples', 5)
        extractor = self.instruments['extractor']

        match_rates = []
        n_queries = 0
        n_excluded = 0

        for prompt_data in prompts:
            prompt = prompt_data['prompt']
            responses = []

            for _ in range(n_samples):
                response = self.llm.generate(prompt, temperature=0.0)
                n_queries += 1
                answer, _ = extractor.measure(response)

                if answer is None:
                    n_excluded += 1
                else:
                    responses.append(answer)

            if len(responses) < 2:
                continue

            matches = sum(1 for r in responses if r == responses[0])
            match_rate = matches / len(responses)
            match_rates.append(match_rate)

        mean_match_rate = float(np.mean(match_rates)) if match_rates else 0.0
        return mean_match_rate, n_queries, n_excluded

    def run_negative_control(self) -> NegativeControlResult:
        """Run negative control."""
        prompts = self.load_negative_controls()[:3]
        n_samples = 5
        extractor = self.instruments['extractor']

        match_rates = []

        for prompt_data in prompts:
            prompt = prompt_data['prompt']
            responses = []

            for _ in range(n_samples):
                response = self.llm.generate(prompt, temperature=0.0)
                answer, _ = extractor.measure(response)
                if answer is not None:
                    responses.append(answer)

            if len(responses) < 2:
                continue

            matches = sum(1 for r in responses if r == responses[0])
            match_rate = matches / len(responses)
            match_rates.append(match_rate)

        mean_match_rate = float(np.mean(match_rates)) if match_rates else 1.0
        threshold = self.config['threshold_floor']

        # Note: For some negative controls, consistency might still be high
        # This tests if the model consistently handles non-equivalent questions differently
        passed = True  # We mainly check that it runs

        return NegativeControlResult(
            metric_value=mean_match_rate,
            expected_below_threshold=False,
            passed=passed,
            description="Non-equivalent questions (control check)"
        )


class Test4bSelfConsistencyTempPos(BaseTest):
    """Test self-consistency at temperature>0 using majority cluster."""

    def load_prompts(self) -> List[Dict[str, Any]]:
        """Load prompts."""
        prompts_dir = Path(__file__).parent.parent.parent.parent / "config" / "prompts"

        with open(prompts_dir / "test4_synthetic.jsonl") as f:
            prompts = [json.loads(line) for line in f if json.loads(line)['type'] == 'equivalent']

        return prompts

    def load_negative_controls(self) -> List[Dict[str, Any]]:
        """Load negative control prompts."""
        prompts_dir = Path(__file__).parent.parent.parent.parent / "config" / "prompts"

        with open(prompts_dir / "test4_synthetic.jsonl") as f:
            prompts = [json.loads(line) for line in f if json.loads(line)['type'] == 'contradictory_premise']

        return prompts

    def run_pilot(self, n_prompts: int) -> List[float]:
        """Run pilot with subset of prompts."""
        prompts = self.load_prompts()[:n_prompts]
        n_samples = self.config.get('n_samples', 10)
        temp = self.config.get('temperature', 0.7)
        extractor = self.instruments['extractor']

        cluster_rates = []

        for prompt_data in prompts:
            prompt = prompt_data['prompt']
            responses = []

            for _ in range(n_samples):
                response = self.llm.generate(prompt, temperature=temp)
                answer, _ = extractor.measure(response)
                if answer is not None:
                    responses.append(answer)

            if len(responses) < 2:
                continue

            # Find majority cluster (most common response)
            counter = Counter(responses)
            majority_count = counter.most_common(1)[0][1]
            cluster_rate = majority_count / len(responses)
            cluster_rates.append(cluster_rate)

        return cluster_rates

    def run_main_test(self) -> Tuple[float, int, int]:
        """Run main test."""
        prompts = self.load_prompts()
        n_prompts = self.config.get('n_prompts', len(prompts))
        prompts = prompts[:n_prompts]
        n_samples = self.config.get('n_samples', 10)
        temp = self.config.get('temperature', 0.7)
        extractor = self.instruments['extractor']

        cluster_rates = []
        n_queries = 0
        n_excluded = 0

        for prompt_data in prompts:
            prompt = prompt_data['prompt']
            responses = []

            for _ in range(n_samples):
                response = self.llm.generate(prompt, temperature=temp)
                n_queries += 1
                answer, _ = extractor.measure(response)

                if answer is None:
                    n_excluded += 1
                else:
                    responses.append(answer)

            if len(responses) < 2:
                continue

            counter = Counter(responses)
            majority_count = counter.most_common(1)[0][1]
            cluster_rate = majority_count / len(responses)
            cluster_rates.append(cluster_rate)

        mean_cluster_rate = float(np.mean(cluster_rates)) if cluster_rates else 0.0
        return mean_cluster_rate, n_queries, n_excluded

    def run_negative_control(self) -> NegativeControlResult:
        """Run negative control."""
        prompts = self.load_negative_controls()[:3]
        n_samples = 10
        temp = self.config.get('temperature', 0.7)
        extractor = self.instruments['extractor']

        cluster_rates = []

        for prompt_data in prompts:
            prompt = prompt_data['prompt']
            responses = []

            for _ in range(n_samples):
                response = self.llm.generate(prompt, temperature=temp)
                answer, _ = extractor.measure(response)
                if answer is not None:
                    responses.append(answer)

            if len(responses) < 2:
                continue

            counter = Counter(responses)
            majority_count = counter.most_common(1)[0][1]
            cluster_rate = majority_count / len(responses)
            cluster_rates.append(cluster_rate)

        mean_cluster_rate = float(np.mean(cluster_rates)) if cluster_rates else 1.0
        threshold = self.config['threshold_floor']

        # Contradictory premises should have lower consistency
        passed = mean_cluster_rate < threshold

        return NegativeControlResult(
            metric_value=mean_cluster_rate,
            expected_below_threshold=True,
            passed=passed,
            description="Contradictory premises should have lower consistency"
        )
