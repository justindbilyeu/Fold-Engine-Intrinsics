"""Anthropic Claude API client."""

import logging
import os
import time
from typing import Any, Dict, Optional

from anthropic import Anthropic

from intrinsic_tests.llm.base import LLMClient

logger = logging.getLogger(__name__)


class AnthropicClient(LLMClient):
    """Client for Anthropic Claude API."""

    def __init__(self, config: Dict[str, Any]):
        """Initialize Anthropic client.

        Args:
            config: Model configuration
        """
        super().__init__(config)

        api_key = os.environ.get('ANTHROPIC_API_KEY')
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable not set")

        self.client = Anthropic(api_key=api_key)
        self.retry_max_attempts = config.get('retry_max_attempts', 3)
        self.retry_delay = config.get('retry_delay_seconds', 2.0)

    def generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ) -> str:
        """Generate response using Claude API.

        Args:
            prompt: Input prompt
            temperature: Override temperature
            max_tokens: Override max tokens

        Returns:
            Generated response text

        Raises:
            Exception: If all retries fail
        """
        temp = temperature if temperature is not None else self.temperature
        tokens = max_tokens if max_tokens is not None else self.max_tokens

        for attempt in range(self.retry_max_attempts):
            try:
                logger.debug(f"Generating response (attempt {attempt + 1}/{self.retry_max_attempts})")

                response = self.client.messages.create(
                    model=self.model_id,
                    max_tokens=tokens,
                    temperature=temp,
                    messages=[{"role": "user", "content": prompt}],
                    timeout=self.timeout
                )

                return response.content[0].text

            except Exception as e:
                logger.warning(f"Generation failed (attempt {attempt + 1}): {e}")

                if attempt < self.retry_max_attempts - 1:
                    time.sleep(self.retry_delay * (attempt + 1))
                else:
                    logger.error(f"All retry attempts failed")
                    raise

    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return {
            "provider": "anthropic",
            "model_id": self.model_id,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens
        }
