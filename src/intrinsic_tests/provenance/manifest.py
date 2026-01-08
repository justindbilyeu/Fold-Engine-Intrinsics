"""Run manifest generation with full provenance."""

import logging
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from intrinsic_tests.core.models import RunManifest, RunProvenance, SuiteConfig, SuiteState
from intrinsic_tests.provenance.hashing import hash_file, hash_directory, hash_dict

logger = logging.getLogger(__name__)


class ManifestGenerator:
    """Generate run manifests with complete provenance."""

    def __init__(self, config: SuiteConfig):
        """Initialize generator.

        Args:
            config: Suite configuration
        """
        self.config = config
        self.repo_root = Path(__file__).parent.parent.parent.parent

    def get_git_info(self) -> Dict[str, Any]:
        """Get git repository information.

        Returns:
            Dictionary with git commit, branch, and dirty status
        """
        try:
            commit = subprocess.check_output(
                ['git', 'rev-parse', 'HEAD'],
                cwd=self.repo_root,
                stderr=subprocess.DEVNULL
            ).decode().strip()

            branch = subprocess.check_output(
                ['git', 'rev-parse', '--abbrev-ref', 'HEAD'],
                cwd=self.repo_root,
                stderr=subprocess.DEVNULL
            ).decode().strip()

            # Check if working directory is dirty
            status = subprocess.check_output(
                ['git', 'status', '--porcelain'],
                cwd=self.repo_root,
                stderr=subprocess.DEVNULL
            ).decode().strip()

            dirty = len(status) > 0

            return {
                'commit': commit,
                'branch': branch,
                'dirty': dirty
            }
        except Exception as e:
            logger.warning(f"Failed to get git info: {e}")
            return {
                'commit': 'unknown',
                'branch': 'unknown',
                'dirty': False
            }

    def get_instrument_versions(self) -> Dict[str, str]:
        """Get versions of all instruments.

        Returns:
            Dictionary mapping instrument names to version strings
        """
        from intrinsic_tests.instruments.embedding import EmbeddingInstrument
        from intrinsic_tests.instruments.extractor import AnswerExtractor

        versions = {}

        # Embedding instrument
        emb_config = self.config.instruments.embedding
        emb_inst = EmbeddingInstrument(emb_config)
        versions['embedding'] = emb_inst.get_version()

        # Extractor
        ext_config = self.config.instruments.extractor
        ext_inst = AnswerExtractor(ext_config)
        versions['extractor'] = ext_inst.get_version()

        return versions

    def generate_provenance(self) -> RunProvenance:
        """Generate provenance metadata.

        Returns:
            RunProvenance object
        """
        git_info = self.get_git_info()

        # Hash config
        config_path = self.repo_root / "config" / "intrinsic_suite.yaml"
        config_hash = hash_file(config_path) if config_path.exists() else "unknown"

        # Hash prompts directory
        prompts_dir = self.repo_root / "config" / "prompts"
        prompts_hash = hash_directory(prompts_dir) if prompts_dir.exists() else "unknown"

        # Hash schemas directory
        schemas_dir = self.repo_root / "schemas"
        schemas_hash = hash_directory(schemas_dir) if schemas_dir.exists() else "unknown"

        # Get instrument versions
        instrument_versions = self.get_instrument_versions()

        return RunProvenance(
            git_commit=git_info['commit'],
            git_dirty=git_info['dirty'],
            git_branch=git_info.get('branch'),
            python_version=sys.version,
            platform=platform.platform(),
            config_hash=config_hash,
            prompts_hash=prompts_hash,
            schemas_hash=schemas_hash,
            instrument_versions=instrument_versions
        )

    def generate(
        self,
        run_id: str,
        run_type: str,
        results: Dict[str, Any],
        state: Optional[SuiteState] = None
    ) -> RunManifest:
        """Generate complete run manifest.

        Args:
            run_id: Unique run identifier
            run_type: Type of run (pilot or main)
            results: Aggregated results
            state: Suite state (optional, will use config if not provided)

        Returns:
            RunManifest object
        """
        if state is None:
            state = SuiteState(self.config.metadata.get('state', 'DRAFT'))

        provenance = self.generate_provenance()

        # Config snapshot
        config_snapshot = {
            'config_hash': provenance.config_hash,
            'model_id': self.config.model.model_id,
            'temperature': self.config.model.temperature,
            'tests_enabled': [
                test_id for test_id, test_cfg in self.config.tests.items()
                if test_cfg.enabled
            ]
        }

        manifest = RunManifest(
            run_id=run_id,
            run_type=run_type,
            timestamp=datetime.now(),
            state=state,
            config=config_snapshot,
            results=results,
            provenance=provenance
        )

        return manifest

    def save(self, manifest: RunManifest, output_path: Path) -> None:
        """Save manifest to file.

        Args:
            manifest: RunManifest object
            output_path: Path to save manifest
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            f.write(manifest.model_dump_json(indent=2))

        logger.info(f"Saved manifest to {output_path}")
