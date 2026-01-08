"""LiteLLM client for multi-provider support."""

import logging
import time
from typing import Any, Dict, Optional

import litellm

from intrinsic_tests.llm.base import LLMClient

logger = logging.getLogger(__name__)


class LiteLLMClient(LLMClient):
    """Client using LiteLLM for multi-provider support."""

    def __init__(self, config: Dict[str, Any]):
        """Initialize LiteLLM client.

        Args:
            config: Model configuration
        """
        super().__init__(config)
        self.retry_max_attempts = config.get('retry_max_attempts', 3)
        self.retry_delay = config.get('retry_delay_seconds', 2.0)

        # Configure LiteLLM
        litellm.set_verbose = False

    def generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ) -> str:
        """Generate response using LiteLLM.

        Args:
            prompt: Input prompt
            temperature: Override temperature
            max_tokens: Override max tokens

        Returns:
            Generated response text
        """
        temp = temperature if temperature is not None else self.temperature
        tokens = max_tokens if max_tokens is not None else self.max_tokens

        for attempt in range(self.retry_max_attempts):
            try:
                logger.debug(f"Generating response (attempt {attempt + 1}/{self.retry_max_attempts})")

                response = litellm.completion(
                    model=self.model_id,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temp,
                    max_tokens=tokens,
                    timeout=self.timeout
                )

                return response.choices[0].message.content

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
            "provider": "litellm",
            "model_id": self.model_id,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens
        }
