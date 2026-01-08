"""Pydantic models for configuration and results."""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class SuiteState(str, Enum):
    """Test suite state machine."""
    DRAFT = "DRAFT"
    PILOT = "PILOT"
    FREEZE = "FREEZE"
    LOCKED = "LOCKED"


class ModelConfig(BaseModel):
    """LLM model configuration."""
    provider: str
    model_id: str
    temperature: float = 0.0
    max_tokens: int = 2048
    retry_max_attempts: int = 3
    retry_delay_seconds: float = 2.0
    timeout_seconds: float = 60.0


class InstrumentConfig(BaseModel):
    """Instrument configuration."""
    embedding: Dict[str, Any]
    extractor: Dict[str, Any]


class TestConfig(BaseModel):
    """Individual test configuration."""
    enabled: bool = True
    n_prompts: int
    metric: str
    threshold_floor: float
    threshold_k_sigma: float
    negative_control: Dict[str, Any]

    # Test-specific fields (optional)
    n_repeats: Optional[int] = None
    n_samples: Optional[int] = None
    n_permutations: Optional[int] = None
    temperature: Optional[float] = None


class PilotConfig(BaseModel):
    """Pilot run configuration."""
    enabled: bool = True
    n_prompts_per_test: int = 5
    calibration_method: str = "bounded_threshold"
    save_pilot_thresholds: bool = True


class OutputConfig(BaseModel):
    """Output configuration."""
    base_dir: str = "outputs"
    create_subdirs: bool = True
    save_raw_responses: bool = True
    save_run_metadata: bool = True
    save_run_manifest: bool = True
    validate_schemas: bool = True


class LoggingConfig(BaseModel):
    """Logging configuration."""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file: str = "outputs/logs/intrinsic_tests.log"
    console: bool = True


class ProvenanceConfig(BaseModel):
    """Provenance capture configuration."""
    capture_git_commit: bool = True
    capture_environment: bool = True
    hash_config: bool = True
    hash_prompts: bool = True
    hash_schemas: bool = True
    log_model_revisions: bool = True


class SuiteConfig(BaseModel):
    """Complete suite configuration."""
    metadata: Dict[str, Any]
    model: ModelConfig
    instruments: InstrumentConfig
    tests: Dict[str, TestConfig]
    pilot: PilotConfig
    output: OutputConfig
    logging: LoggingConfig
    provenance: ProvenanceConfig


class PilotStats(BaseModel):
    """Pilot calibration statistics."""
    mean: float
    std: float
    n: int
    computed_threshold: float
    floor: float
    k_sigma: float


class NegativeControlResult(BaseModel):
    """Negative control test result."""
    metric_value: float
    expected_below_threshold: bool
    passed: bool
    description: str


class TestResult(BaseModel):
    """Individual test result."""
    test_id: str
    status: str
    metric_value: float
    threshold: float
    passed: bool
    timestamp: datetime
    pilot_stats: Optional[PilotStats] = None
    negative_control: Optional[NegativeControlResult] = None
    n_queries: int
    n_excluded: int
    execution_time_seconds: float
    error: Optional[str] = None


class QueryMetadata(BaseModel):
    """Per-query execution metadata."""
    query_id: str
    test_id: str
    prompt: str
    response: str
    extracted_answer: Optional[str]
    extraction_method: str
    timestamp: datetime
    latency_seconds: float
    model_id: str
    temperature: float
    retry_count: int = 0
    error: Optional[str] = None


class RunProvenance(BaseModel):
    """Run provenance metadata."""
    git_commit: str
    git_dirty: bool
    git_branch: Optional[str] = None
    python_version: str
    platform: str
    config_hash: str
    prompts_hash: str
    schemas_hash: str
    instrument_versions: Dict[str, str]


class RunManifest(BaseModel):
    """Complete run manifest."""
    run_id: str
    run_type: str
    timestamp: datetime
    state: SuiteState
    config: Dict[str, Any]
    results: Dict[str, Any]
    provenance: RunProvenance
