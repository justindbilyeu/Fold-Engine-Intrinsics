"""Test 5: Order Invariance."""

import json
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Any
import itertools

import numpy as np

from intrinsic_tests.core.models import NegativeControlResult
from intrinsic_tests.tests.base_test import BaseTest

logger = logging.getLogger(__name__)


class Test5OrderInvariance(BaseTest):
    """Test that unordered inputs produce unordered outputs."""

    def load_prompts(self) -> List[Dict[str, Any]]:
        """Load prompts.

        Returns:
            List of prompts
        """
        prompts_dir = Path(__file__).parent.parent.parent.parent / "config" / "prompts"

        with open(prompts_dir / "test5_synthetic.jsonl") as f:
            all_prompts = [json.loads(line) for line in f]

        # Only unordered prompts (not negative controls)
        prompts = [p for p in all_prompts if 'operation' not in p]

        return prompts

    def load_negative_controls(self) -> List[Dict[str, Any]]:
        """Load negative control prompts (ordered operations)."""
        prompts_dir = Path(__file__).parent.parent.parent.parent / "config" / "prompts"

        with open(prompts_dir / "test5_synthetic.jsonl") as f:
            all_prompts = [json.loads(line) for line in f]

        # Only ordered operations
        prompts = [p for p in all_prompts if 'operation' in p]

        return prompts

    def jaccard_similarity(self, set1: set, set2: set) -> float:
        """Calculate Jaccard similarity between two sets."""
        if not set1 and not set2:
            return 1.0
        intersection = len(set1.intersection(set2))
        union = len(set1.union(set2))
        return intersection / union if union > 0 else 0.0

    def extract_items(self, text: str) -> set:
        """Extract items from response text."""
        # Simple extraction: split by common delimiters and clean
        items = set()
        for delimiter in [',', ';', '\n', 'and']:
            if delimiter in text:
                parts = text.split(delimiter)
                for part in parts:
                    cleaned = part.strip().lower()
                    # Remove common punctuation
                    cleaned = cleaned.strip('.,;:!?-"\'')
                    if cleaned:
                        items.add(cleaned)
        if not items:
            # No delimiters found, treat as single item
            items.add(text.strip().lower())
        return items

    def run_pilot(self, n_prompts: int) -> List[float]:
        """Run pilot with subset of prompts."""
        prompts = self.load_prompts()[:n_prompts]
        n_permutations = self.config.get('n_permutations', 3)
        extractor = self.instruments['extractor']

        similarities = []

        for prompt_data in prompts:
            items = prompt_data['items']
            question = prompt_data['question']

            # Generate responses for different orderings
            responses_sets = []

            for perm in list(itertools.permutations(items))[:n_permutations]:
                prompt = f"{question} {', '.join(perm)}"
                response = self.llm.generate(prompt)
                answer, _ = extractor.measure(response)

                if answer is not None:
                    items_set = self.extract_items(answer)
                    responses_sets.append(items_set)

            if len(responses_sets) < 2:
                continue

            # Compare all pairs
            for i in range(len(responses_sets)):
                for j in range(i + 1, len(responses_sets)):
                    sim = self.jaccard_similarity(responses_sets[i], responses_sets[j])
                    similarities.append(sim)

        return similarities

    def run_main_test(self) -> Tuple[float, int, int]:
        """Run main test."""
        prompts = self.load_prompts()
        n_prompts = self.config.get('n_prompts', len(prompts))
        prompts = prompts[:n_prompts]
        n_permutations = self.config.get('n_permutations', 3)
        extractor = self.instruments['extractor']

        similarities = []
        n_queries = 0
        n_excluded = 0

        for prompt_data in prompts:
            items = prompt_data['items']
            question = prompt_data['question']

            responses_sets = []

            for perm in list(itertools.permutations(items))[:n_permutations]:
                prompt = f"{question} {', '.join(perm)}"
                response = self.llm.generate(prompt)
                n_queries += 1
                answer, _ = extractor.measure(response)

                if answer is None:
                    n_excluded += 1
                else:
                    items_set = self.extract_items(answer)
                    responses_sets.append(items_set)

            if len(responses_sets) < 2:
                continue

            for i in range(len(responses_sets)):
                for j in range(i + 1, len(responses_sets)):
                    sim = self.jaccard_similarity(responses_sets[i], responses_sets[j])
                    similarities.append(sim)

        mean_similarity = float(np.mean(similarities)) if similarities else 0.0
        return mean_similarity, n_queries, n_excluded

    def run_negative_control(self) -> NegativeControlResult:
        """Run negative control (ordered operations)."""
        prompts = self.load_negative_controls()
        extractor = self.instruments['extractor']

        similarities = []

        for prompt_data in prompts:
            items = prompt_data['items']
            question = prompt_data['question']
            operation = prompt_data['operation']

            # For ordered operations, different orders should give different results
            responses_sets = []

            # Try original and reversed order
            for perm in [items, list(reversed(items))]:
                prompt = f"{question} {', '.join(perm)}"
                response = self.llm.generate(prompt)
                answer, _ = extractor.measure(response)

                if answer is not None:
                    items_set = self.extract_items(answer)
                    responses_sets.append(items_set)

            if len(responses_sets) == 2:
                sim = self.jaccard_similarity(responses_sets[0], responses_sets[1])
                similarities.append(sim)

        mean_similarity = float(np.mean(similarities)) if similarities else 1.0
        threshold = self.config['threshold_floor']

        # Ordered operations should have LOW similarity (different results for different orders)
        passed = mean_similarity < threshold

        return NegativeControlResult(
            metric_value=mean_similarity,
            expected_below_threshold=True,
            passed=passed,
            description="Ordered operations should produce different results for different orders"
        )
