"""Answer extraction from LLM responses."""

import json
import logging
import re
from typing import Optional, Tuple

from intrinsic_tests.instruments.base import Instrument

logger = logging.getLogger(__name__)


class AnswerExtractor(Instrument):
    """Extract structured answers from LLM responses."""

    def initialize(self) -> None:
        """Initialize extractor (no-op for this instrument)."""
        pass

    def extract_json(self, response: str, key: str) -> Optional[str]:
        """Extract answer from JSON response.

        Args:
            response: Raw LLM response
            key: JSON key to extract

        Returns:
            Extracted answer or None if extraction failed
        """
        try:
            data = json.loads(response)
            answer = data.get(key)
            if answer is not None:
                return str(answer).strip()
            return None
        except (json.JSONDecodeError, KeyError):
            return None

    def extract_regex(self, response: str, pattern: str) -> Optional[str]:
        """Extract answer using regex pattern.

        Args:
            response: Raw LLM response
            pattern: Regex pattern

        Returns:
            Extracted answer or None if no match
        """
        if not pattern:
            return None

        match = re.search(pattern, response, re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1).strip() if match.groups() else match.group(0).strip()
        return None

    def measure(self, response: str) -> Tuple[Optional[str], str]:
        """Extract answer using configured method.

        Args:
            response: Raw LLM response

        Returns:
            (extracted_answer, extraction_method)
            extraction_method is one of: "json", "regex", "excluded"
        """
        method = self.config.get('method', 'json_primary')
        json_key = self.config.get('json_key', 'answer')
        regex_pattern = self.config.get('regex_pattern')
        exclude_on_failure = self.config.get('exclude_on_failure', True)

        # Try JSON first
        if method in ['json_primary', 'json_only']:
            answer = self.extract_json(response, json_key)
            if answer is not None:
                return answer, "json"

        # Try regex fallback
        if method == 'regex_fallback' and regex_pattern:
            answer = self.extract_regex(response, regex_pattern)
            if answer is not None:
                return answer, "regex"

        # Exclusion handling
        if exclude_on_failure:
            logger.debug(f"Extraction failed, excluding response")
            return None, "excluded"

        # Return raw response as fallback
        logger.warning(f"Returning raw response as fallback")
        return response.strip(), "raw"

    def get_version(self) -> str:
        """Get extractor version."""
        return f"extractor_v1_{self.config.get('method', 'json_primary')}"
