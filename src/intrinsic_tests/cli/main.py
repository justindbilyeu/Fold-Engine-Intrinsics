"""Command-line interface for intrinsic test suite."""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import click

from intrinsic_tests.core.config import ConfigLoader
from intrinsic_tests.core.state_machine import StateMachine
from intrinsic_tests.core.models import SuiteState
from intrinsic_tests.runner.executor import TestExecutor
from intrinsic_tests.provenance.manifest import ManifestGenerator


def setup_logging(level: str, log_file: Path) -> None:
    """Setup logging configuration.

    Args:
        level: Logging level
        log_file: Path to log file
    """
    log_file.parent.mkdir(parents=True, exist_ok=True)

    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    # File handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level))
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)


@click.group()
@click.option('--config', type=click.Path(exists=True), help='Path to config file')
@click.pass_context
def cli(ctx, config):
    """Intrinsic LLM Test Suite CLI."""
    ctx.ensure_object(dict)
    ctx.obj['config_path'] = config


@cli.command()
@click.option('--n-prompts', type=int, help='Number of prompts per test (overrides config)')
@click.pass_context
def pilot(ctx, n_prompts):
    """Run pilot calibration study."""
    click.echo("🧪 Starting pilot calibration...")

    # Load config
    config_path = ctx.obj.get('config_path')
    loader = ConfigLoader(config_path)
    config = loader.load()

    # Setup logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(config.output.base_dir) / f"pilot_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    log_file = output_dir / "pilot.log"
    setup_logging(config.logging.level, log_file)

    logger = logging.getLogger(__name__)
    logger.info("Starting pilot run")

    # Override n_prompts if provided
    if n_prompts:
        config.pilot.n_prompts_per_test = n_prompts

    # Create executor and run pilot
    executor = TestExecutor(config)

    try:
        pilot_stats = executor.run_pilot(output_dir)

        # Generate manifest
        manifest_gen = ManifestGenerator(config)

        results_summary = {
            'tests_completed': len(pilot_stats),
            'tests_failed': 0,
            'total_queries': 0,
            'total_excluded': 0,
            'execution_time_seconds': 0.0
        }

        manifest = manifest_gen.generate(
            run_id=f"pilot_{timestamp}",
            run_type="pilot",
            results=results_summary
        )

        manifest_gen.save(manifest, output_dir / "run_manifest.json")

        # Save results
        results_file = output_dir / "pilot_stats.json"
        with open(results_file, 'w') as f:
            stats_dict = {
                test_id: stats.model_dump()
                for test_id, stats in pilot_stats.items()
            }
            json.dump(stats_dict, f, indent=2)

        click.echo(f"\n✅ Pilot calibration complete!")
        click.echo(f"📊 Results saved to: {output_dir}")
        click.echo(f"\nThresholds computed:")
        for test_id, stats in pilot_stats.items():
            click.echo(f"  {test_id}: {stats.computed_threshold:.4f}")

        click.echo(f"\nNext steps:")
        click.echo(f"  1. Review pilot results in {output_dir}")
        click.echo(f"  2. Run 'intrinsic-tests freeze' to lock methodology")
        click.echo(f"  3. Run 'intrinsic-tests main' to execute full suite")

    except Exception as e:
        logger.error(f"Pilot run failed: {e}", exc_info=True)
        click.echo(f"\n❌ Pilot run failed: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.pass_context
def freeze(ctx):
    """Freeze methodology and transition to LOCKED state."""
    click.echo("🔒 Freezing methodology...")

    # Load config
    config_path = ctx.obj.get('config_path')
    sm = StateMachine(config_path)

    click.echo(f"Current state: {sm.current_state.value}")

    # Check if we can transition to LOCKED
    # DRAFT -> PILOT -> FREEZE -> LOCKED
    if sm.current_state == SuiteState.DRAFT:
        click.echo("\n⚠️  Warning: You haven't run a pilot yet!")
        if not click.confirm("Do you want to skip pilot and go directly to LOCKED?"):
            click.echo("Please run 'intrinsic-tests pilot' first.")
            return

        # Transition through states
        sm.transition(SuiteState.PILOT)
        sm.transition(SuiteState.FREEZE)
        sm.transition(SuiteState.LOCKED)

    elif sm.current_state == SuiteState.PILOT:
        click.echo("\n⚠️  This will permanently lock the methodology.")
        click.echo("After freezing, thresholds cannot be changed without a new preregistration.")

        if not click.confirm("Are you sure you want to freeze the methodology?"):
            click.echo("Freeze cancelled.")
            return

        sm.transition(SuiteState.FREEZE)
        sm.transition(SuiteState.LOCKED)

    elif sm.current_state == SuiteState.FREEZE:
        sm.transition(SuiteState.LOCKED)

    elif sm.current_state == SuiteState.LOCKED:
        click.echo("✅ Methodology is already locked.")
        return

    click.echo(f"\n✅ Methodology frozen! State: {sm.current_state.value}")
    click.echo("You can now run the full test suite with 'intrinsic-tests main'")


@cli.command()
@click.option('--tests', help='Comma-separated list of test IDs to run')
@click.pass_context
def main(ctx, tests):
    """Run full test suite."""
    click.echo("🚀 Starting full test suite...")

    # Load config
    config_path = ctx.obj.get('config_path')
    loader = ConfigLoader(config_path)
    config = loader.load()

    # Setup logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(config.output.base_dir) / f"main_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    log_file = output_dir / "main.log"
    setup_logging(config.logging.level, log_file)

    logger = logging.getLogger(__name__)
    logger.info("Starting main run")

    # Load pilot stats if available
    pilot_stats = None
    pilot_stats_file = Path(config.output.base_dir) / "pilot_stats.json"
    if pilot_stats_file.exists():
        logger.info(f"Loading pilot stats from {pilot_stats_file}")
        with open(pilot_stats_file, 'r') as f:
            from intrinsic_tests.core.models import PilotStats
            pilot_stats_dict = json.load(f)
            pilot_stats = {
                test_id: PilotStats(**stats)
                for test_id, stats in pilot_stats_dict.items()
            }

    # Create executor
    executor = TestExecutor(config)

    try:
        # Run all tests
        results = executor.run_all(
            pilot_stats=pilot_stats,
            use_pilot_thresholds=(pilot_stats is not None)
        )

        # Aggregate results
        tests_passed = sum(1 for r in results.values() if r.passed)
        tests_failed = sum(1 for r in results.values() if not r.passed and r.status == "completed")
        total_queries = sum(r.n_queries for r in results.values())
        total_excluded = sum(r.n_excluded for r in results.values())
        total_time = sum(r.execution_time_seconds for r in results.values())

        # Save results
        results_file = output_dir / "results.json"
        with open(results_file, 'w') as f:
            results_dict = {
                test_id: result.model_dump()
                for test_id, result in results.items()
            }
            json.dump(results_dict, f, indent=2)

        # Generate manifest
        manifest_gen = ManifestGenerator(config)

        results_summary = {
            'tests_passed': tests_passed,
            'tests_failed': tests_failed,
            'total_queries': total_queries,
            'total_excluded': total_excluded,
            'execution_time_seconds': total_time
        }

        manifest = manifest_gen.generate(
            run_id=f"main_{timestamp}",
            run_type="main",
            results=results_summary
        )

        manifest_gen.save(manifest, output_dir / "run_manifest.json")

        # Print summary
        click.echo(f"\n✅ Test suite complete!")
        click.echo(f"📊 Results saved to: {output_dir}")
        click.echo(f"\nSummary:")
        click.echo(f"  Tests passed: {tests_passed}/{len(results)}")
        click.echo(f"  Tests failed: {tests_failed}/{len(results)}")
        click.echo(f"  Total queries: {total_queries}")
        click.echo(f"  Excluded queries: {total_excluded}")
        click.echo(f"  Execution time: {total_time:.1f}s")

        click.echo(f"\nIndividual test results:")
        for test_id, result in results.items():
            status_icon = "✅" if result.passed else "❌"
            click.echo(f"  {status_icon} {test_id}: {result.metric_value:.4f} (threshold: {result.threshold:.4f})")

        if tests_failed > 0:
            sys.exit(1)

    except Exception as e:
        logger.error(f"Main run failed: {e}", exc_info=True)
        click.echo(f"\n❌ Main run failed: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.pass_context
def info(ctx):
    """Show suite status and configuration."""
    config_path = ctx.obj.get('config_path')
    loader = ConfigLoader(config_path)
    config = loader.load()

    sm = StateMachine(config_path)

    click.echo("📋 Intrinsic Test Suite Status\n")
    click.echo(f"Version: {config.metadata.get('version', 'unknown')}")
    click.echo(f"State: {sm.current_state.value}")
    click.echo(f"Model: {config.model.model_id}")
    click.echo(f"Temperature: {config.model.temperature}")

    click.echo(f"\nEnabled tests:")
    for test_id, test_config in config.tests.items():
        if test_config.enabled:
            click.echo(f"  ✓ {test_id}")
            click.echo(f"    Floor: {test_config.threshold_floor:.2f}")
            click.echo(f"    k-sigma: {test_config.threshold_k_sigma}")


if __name__ == '__main__':
    cli()
