"""Base class for LLM clients."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional


class LLMClient(ABC):
    """Abstract base class for LLM clients."""

    def __init__(self, config: Dict[str, Any]):
        """Initialize client.

        Args:
            config: Model configuration
        """
        self.config = config
        self.model_id = config['model_id']
        self.temperature = config.get('temperature', 0.0)
        self.max_tokens = config.get('max_tokens', 2048)
        self.timeout = config.get('timeout_seconds', 60.0)

    @abstractmethod
    def generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ) -> str:
        """Generate response from prompt.

        Args:
            prompt: Input prompt
            temperature: Override default temperature
            max_tokens: Override default max tokens

        Returns:
            Generated response text
        """
        pass

    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information for provenance."""
        pass
