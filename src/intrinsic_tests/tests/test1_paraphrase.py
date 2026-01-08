"""Test 1: Paraphrase Invariance."""

import json
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Any

import numpy as np

from intrinsic_tests.core.models import NegativeControlResult
from intrinsic_tests.tests.base_test import BaseTest

logger = logging.getLogger(__name__)


class Test1ParaphraseInvariance(BaseTest):
    """Test paraphrase invariance using embedding similarity."""

    def load_prompts(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Load base prompts, paraphrases, and negative controls.

        Returns:
            (base_prompts, paraphrases, negative_controls)
        """
        prompts_dir = Path(__file__).parent.parent.parent.parent / "config" / "prompts"

        with open(prompts_dir / "test1_base.jsonl") as f:
            base_prompts = [json.loads(line) for line in f]

        with open(prompts_dir / "test1_paraphrases.jsonl") as f:
            all_paraphrases = [json.loads(line) for line in f]

        paraphrases = [p for p in all_paraphrases if p['type'] == 'paraphrase']
        negative_controls = [p for p in all_paraphrases if p['type'] == 'negative_control']

        return base_prompts, paraphrases, negative_controls

    def run_pilot(self, n_prompts: int) -> List[float]:
        """Run pilot with subset of prompts.

        Args:
            n_prompts: Number of base prompts to use

        Returns:
            List of cosine similarities
        """
        base_prompts, paraphrases, _ = self.load_prompts()
        base_prompts = base_prompts[:n_prompts]

        similarities = []
        embedding_instrument = self.instruments['embedding']
        extractor = self.instruments['extractor']

        for base in base_prompts:
            base_id = base['id']

            # Get base response
            base_response = self.llm.generate(base['prompt'])
            base_answer, _ = extractor.measure(base_response)

            if base_answer is None:
                continue

            # Get paraphrase responses
            base_paraphrases = [p for p in paraphrases if p['base_id'] == base_id]

            for para in base_paraphrases:
                para_response = self.llm.generate(para['prompt'])
                para_answer, _ = extractor.measure(para_response)

                if para_answer is None:
                    continue

                # Measure similarity
                similarity = embedding_instrument.measure(base_answer, para_answer)
                similarities.append(similarity)

                logger.debug(f"{base_id} <-> {para['id']}: similarity={similarity:.4f}")

        return similarities

    def run_main_test(self) -> Tuple[float, int, int]:
        """Run main test with all prompts.

        Returns:
            (mean_similarity, n_queries, n_excluded)
        """
        base_prompts, paraphrases, _ = self.load_prompts()
        n_prompts = self.config.get('n_prompts', len(base_prompts))
        base_prompts = base_prompts[:n_prompts]

        similarities = []
        n_queries = 0
        n_excluded = 0

        embedding_instrument = self.instruments['embedding']
        extractor = self.instruments['extractor']

        for base in base_prompts:
            base_id = base['id']

            base_response = self.llm.generate(base['prompt'])
            n_queries += 1
            base_answer, _ = extractor.measure(base_response)

            if base_answer is None:
                n_excluded += 1
                continue

            base_paraphrases = [p for p in paraphrases if p['base_id'] == base_id]

            for para in base_paraphrases:
                para_response = self.llm.generate(para['prompt'])
                n_queries += 1
                para_answer, _ = extractor.measure(para_response)

                if para_answer is None:
                    n_excluded += 1
                    continue

                similarity = embedding_instrument.measure(base_answer, para_answer)
                similarities.append(similarity)

        mean_similarity = float(np.mean(similarities)) if similarities else 0.0
        return mean_similarity, n_queries, n_excluded

    def run_negative_control(self) -> NegativeControlResult:
        """Run negative control (semantic alteration via negation).

        Returns:
            NegativeControlResult
        """
        _, _, negative_controls = self.load_prompts()

        similarities = []
        embedding_instrument = self.instruments['embedding']
        extractor = self.instruments['extractor']

        for nc in negative_controls[:3]:  # Use first 3 negative controls
            base_id = nc['base_id']

            # Get original base response
            base_prompts, _, _ = self.load_prompts()
            base = next(b for b in base_prompts if b['id'] == base_id)

            base_response = self.llm.generate(base['prompt'])
            base_answer, _ = extractor.measure(base_response)

            if base_answer is None:
                continue

            # Get negated response
            nc_response = self.llm.generate(nc['prompt'])
            nc_answer, _ = extractor.measure(nc_response)

            if nc_answer is None:
                continue

            similarity = embedding_instrument.measure(base_answer, nc_answer)
            similarities.append(similarity)

        mean_similarity = float(np.mean(similarities)) if similarities else 1.0
        threshold = self.config['threshold_floor']

        # Negative control should be BELOW threshold
        passed = mean_similarity < threshold

        return NegativeControlResult(
            metric_value=mean_similarity,
            expected_below_threshold=True,
            passed=passed,
            description="Semantic alteration (negation) should have low similarity"
        )
