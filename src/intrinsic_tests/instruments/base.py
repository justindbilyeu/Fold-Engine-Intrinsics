"""Base class for measurement instruments."""

from abc import ABC, abstractmethod
from typing import Any, Dict


class Instrument(ABC):
    """Abstract base class for measurement instruments."""

    def __init__(self, config: Dict[str, Any]):
        """Initialize instrument.

        Args:
            config: Instrument configuration
        """
        self.config = config
        self._initialized = False

    @abstractmethod
    def initialize(self) -> None:
        """Initialize instrument (load models, etc.)."""
        pass

    @abstractmethod
    def measure(self, *args: Any, **kwargs: Any) -> Any:
        """Perform measurement."""
        pass

    @abstractmethod
    def get_version(self) -> str:
        """Get instrument version for provenance."""
        pass

    def ensure_initialized(self) -> None:
        """Ensure instrument is initialized."""
        if not self._initialized:
            self.initialize()
            self._initialized = True
