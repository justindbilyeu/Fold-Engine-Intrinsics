"""Test suite state machine: DRAFT → PILOT → FREEZE → LOCKED."""

import logging
from pathlib import Path
from typing import Optional

from intrinsic_tests.core.config import ConfigLoader
from intrinsic_tests.core.models import SuiteState

logger = logging.getLogger(__name__)


class StateMachine:
    """Manage test suite state transitions."""

    # Valid state transitions
    TRANSITIONS = {
        SuiteState.DRAFT: [SuiteState.PILOT],
        SuiteState.PILOT: [SuiteState.FREEZE],
        SuiteState.FREEZE: [SuiteState.LOCKED],
        SuiteState.LOCKED: []  # Terminal state
    }

    def __init__(self, config_path: Optional[Path] = None):
        """Initialize state machine.

        Args:
            config_path: Path to config file
        """
        self.config_loader = ConfigLoader(config_path)
        self.current_state = SuiteState(self.config_loader.get_state())

    def can_transition(self, new_state: SuiteState) -> bool:
        """Check if transition is valid.

        Args:
            new_state: Target state

        Returns:
            True if transition is allowed
        """
        return new_state in self.TRANSITIONS[self.current_state]

    def transition(self, new_state: SuiteState) -> None:
        """Transition to new state.

        Args:
            new_state: Target state

        Raises:
            ValueError: If transition is invalid
        """
        if not self.can_transition(new_state):
            raise ValueError(
                f"Invalid transition: {self.current_state.value} → {new_state.value}. "
                f"Valid transitions: {[s.value for s in self.TRANSITIONS[self.current_state]]}"
            )

        logger.info(f"Transitioning: {self.current_state.value} → {new_state.value}")
        self.config_loader.update_state(new_state.value)
        self.current_state = new_state

    def require_state(self, *allowed_states: SuiteState) -> None:
        """Require suite to be in one of the allowed states.

        Args:
            *allowed_states: States that are allowed

        Raises:
            RuntimeError: If current state is not allowed
        """
        if self.current_state not in allowed_states:
            raise RuntimeError(
                f"Operation requires state {[s.value for s in allowed_states]}, "
                f"but current state is {self.current_state.value}"
            )

    def is_locked(self) -> bool:
        """Check if suite is locked (methodology frozen).

        Returns:
            True if in LOCKED state
        """
        return self.current_state == SuiteState.LOCKED
