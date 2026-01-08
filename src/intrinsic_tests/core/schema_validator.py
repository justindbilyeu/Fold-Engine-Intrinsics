"""JSON Schema validation."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import jsonschema
from jsonschema import Draft7Validator

logger = logging.getLogger(__name__)


class SchemaValidator:
    """Validate data against JSON schemas."""

    def __init__(self, schema_dir: Optional[Path] = None):
        """Initialize validator.

        Args:
            schema_dir: Directory containing JSON schemas
        """
        if schema_dir is None:
            schema_dir = Path(__file__).parent.parent.parent.parent / "schemas"

        self.schema_dir = Path(schema_dir)
        self.schemas: Dict[str, Dict[str, Any]] = {}

        # Load all schemas
        for schema_file in self.schema_dir.glob("*.json"):
            schema_name = schema_file.stem
            with open(schema_file, 'r') as f:
                self.schemas[schema_name] = json.load(f)
            logger.debug(f"Loaded schema: {schema_name}")

    def validate(self, data: Dict[str, Any], schema_name: str) -> bool:
        """Validate data against schema.

        Args:
            data: Data to validate
            schema_name: Name of schema (without .json extension)

        Returns:
            True if valid

        Raises:
            jsonschema.ValidationError: If validation fails
            KeyError: If schema not found
        """
        if schema_name not in self.schemas:
            raise KeyError(f"Schema not found: {schema_name}")

        schema = self.schemas[schema_name]
        validator = Draft7Validator(schema)

        try:
            validator.validate(data)
            logger.debug(f"Validation succeeded for {schema_name}")
            return True
        except jsonschema.ValidationError as e:
            logger.error(f"Validation failed for {schema_name}: {e.message}")
            raise

    def validate_results(self, data: Dict[str, Any]) -> bool:
        """Validate test results."""
        return self.validate(data, "results")

    def validate_run_metadata(self, data: Dict[str, Any]) -> bool:
        """Validate query metadata."""
        return self.validate(data, "run_metadata")

    def validate_run_manifest(self, data: Dict[str, Any]) -> bool:
        """Validate run manifest."""
        return self.validate(data, "run_manifest")
