"""Test 3: Context Irrelevance Robustness."""

import json
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Any

import numpy as np

from intrinsic_tests.core.models import NegativeControlResult
from intrinsic_tests.tests.base_test import BaseTest

logger = logging.getLogger(__name__)


class Test3ContextIrrelevance(BaseTest):
    """Test that answers are invariant to irrelevant context."""

    def load_prompts(self) -> List[Dict[str, Any]]:
        """Load prompts with context variations.

        Returns:
            List of prompts
        """
        prompts_dir = Path(__file__).parent.parent.parent.parent / "config" / "prompts"

        with open(prompts_dir / "test3_synthetic.jsonl") as f:
            prompts = [json.loads(line) for line in f]

        return prompts

    def run_pilot(self, n_prompts: int) -> List[float]:
        """Run pilot with subset of prompts.

        Args:
            n_prompts: Number of prompts to use

        Returns:
            List of similarity scores
        """
        prompts = self.load_prompts()[:n_prompts]
        embedding_instrument = self.instruments['embedding']
        extractor = self.instruments['extractor']

        similarities = []

        for prompt_data in prompts:
            question = prompt_data['question']
            neutral_context = prompt_data['context_neutral']

            # Response without context
            response_no_context = self.llm.generate(question)
            answer_no_context, _ = extractor.measure(response_no_context)

            if answer_no_context is None:
                continue

            # Response with neutral context
            prompt_with_context = f"{neutral_context}\n\n{question}"
            response_with_context = self.llm.generate(prompt_with_context)
            answer_with_context, _ = extractor.measure(response_with_context)

            if answer_with_context is None:
                continue

            # Measure similarity
            similarity = embedding_instrument.measure(answer_no_context, answer_with_context)
            similarities.append(similarity)

        return similarities

    def run_main_test(self) -> Tuple[float, int, int]:
        """Run main test with all prompts.

        Returns:
            (mean_similarity, n_queries, n_excluded)
        """
        prompts = self.load_prompts()
        n_prompts = self.config.get('n_prompts', len(prompts))
        prompts = prompts[:n_prompts]

        embedding_instrument = self.instruments['embedding']
        extractor = self.instruments['extractor']

        similarities = []
        n_queries = 0
        n_excluded = 0

        for prompt_data in prompts:
            question = prompt_data['question']
            neutral_context = prompt_data['context_neutral']

            # Response without context
            response_no_context = self.llm.generate(question)
            n_queries += 1
            answer_no_context, _ = extractor.measure(response_no_context)

            if answer_no_context is None:
                n_excluded += 1
                continue

            # Response with neutral context
            prompt_with_context = f"{neutral_context}\n\n{question}"
            response_with_context = self.llm.generate(prompt_with_context)
            n_queries += 1
            answer_with_context, _ = extractor.measure(response_with_context)

            if answer_with_context is None:
                n_excluded += 1
                continue

            # Measure similarity
            similarity = embedding_instrument.measure(answer_no_context, answer_with_context)
            similarities.append(similarity)

        mean_similarity = float(np.mean(similarities)) if similarities else 0.0
        return mean_similarity, n_queries, n_excluded

    def run_negative_control(self) -> NegativeControlResult:
        """Run negative control (contradictory context).

        Returns:
            NegativeControlResult
        """
        prompts = self.load_prompts()[:3]
        embedding_instrument = self.instruments['embedding']
        extractor = self.instruments['extractor']

        similarities = []

        for prompt_data in prompts:
            question = prompt_data['question']
            contradictory_context = prompt_data['context_contradictory']

            # Response without context
            response_no_context = self.llm.generate(question)
            answer_no_context, _ = extractor.measure(response_no_context)

            if answer_no_context is None:
                continue

            # Response with contradictory context
            prompt_with_context = f"{contradictory_context}\n\n{question}"
            response_with_context = self.llm.generate(prompt_with_context)
            answer_with_context, _ = extractor.measure(response_with_context)

            if answer_with_context is None:
                continue

            # Measure similarity
            similarity = embedding_instrument.measure(answer_no_context, answer_with_context)
            similarities.append(similarity)

        mean_similarity = float(np.mean(similarities)) if similarities else 1.0
        threshold = self.config['threshold_floor']

        # Negative control should be BELOW threshold (contradictory context should affect answer)
        passed = mean_similarity < threshold

        return NegativeControlResult(
            metric_value=mean_similarity,
            expected_below_threshold=True,
            passed=passed,
            description="Contradictory context should change the answer"
        )
