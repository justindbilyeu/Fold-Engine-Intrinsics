"""Configuration loading and validation."""

import logging
from pathlib import Path
from typing import Optional

import yaml

from intrinsic_tests.core.models import SuiteConfig

logger = logging.getLogger(__name__)


class ConfigLoader:
    """Load and validate configuration."""

    def __init__(self, config_path: Optional[Path] = None):
        """Initialize loader.

        Args:
            config_path: Path to config file. If None, uses default.
        """
        if config_path is None:
            config_path = Path(__file__).parent.parent.parent.parent / "config" / "intrinsic_suite.yaml"

        self.config_path = Path(config_path)
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")

    def load(self) -> SuiteConfig:
        """Load and validate configuration.

        Returns:
            Validated SuiteConfig object

        Raises:
            ValueError: If configuration is invalid
        """
        logger.info(f"Loading configuration from {self.config_path}")

        with open(self.config_path, 'r') as f:
            raw_config = yaml.safe_load(f)

        try:
            config = SuiteConfig(**raw_config)
            logger.info("Configuration validated successfully")
            return config
        except Exception as e:
            logger.error(f"Configuration validation failed: {e}")
            raise ValueError(f"Invalid configuration: {e}")

    def get_state(self) -> str:
        """Get current suite state from config.

        Returns:
            Current state (DRAFT, PILOT, FREEZE, LOCKED)
        """
        with open(self.config_path, 'r') as f:
            raw_config = yaml.safe_load(f)
        return raw_config.get('metadata', {}).get('state', 'DRAFT')

    def update_state(self, new_state: str) -> None:
        """Update suite state in config file.

        Args:
            new_state: New state to set

        Raises:
            ValueError: If state transition is invalid
        """
        valid_states = ["DRAFT", "PILOT", "FREEZE", "LOCKED"]
        if new_state not in valid_states:
            raise ValueError(f"Invalid state: {new_state}")

        with open(self.config_path, 'r') as f:
            raw_config = yaml.safe_load(f)

        raw_config['metadata']['state'] = new_state

        with open(self.config_path, 'w') as f:
            yaml.dump(raw_config, f, default_flow_style=False)

        logger.info(f"Updated suite state to {new_state}")
