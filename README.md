# Intrinsic LLM Test Suite

**Preregistered black-box tests for evaluating intrinsic LLM properties with no external labels required.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

## Overview

This repository implements a rigorous test suite for measuring five intrinsic properties of Large Language Models:

1. **Paraphrase Invariance** – Similar prompts should yield similar answers
2. **Serving Determinism** – Identical prompts at temperature=0 should produce identical outputs
3. **Context Irrelevance Robustness** – Answers should be invariant to irrelevant context
4. **Self-Consistency** – Multiple samples should converge to consistent answers
5. **Order Invariance** – Unordered inputs should yield unordered outputs

**Key Features:**
- 🔬 **Preregistered methodology** – All thresholds defined before data collection
- 📊 **Pilot-calibrated thresholds** – Data-driven calibration bounded by preregistration floors
- 🔁 **Full reproducibility** – Pinned dependencies, cryptographic hashes, execution manifests
- ⚡ **No external labels** – Self-contained tests using only LLM responses
- 🛡️ **Negative controls** – Every test includes controls to verify measurement validity

## Quick Start

### Installation

```bash
git clone https://github.com/justindbilyeu/Fold-Engine-Intrinsics.git
cd Fold-Engine-Intrinsics
pip install -e .
```

### Set API Key

```bash
export ANTHROPIC_API_KEY="your-api-key-here"
```

### Run Pilot Calibration

```bash
intrinsic-tests pilot
```

This runs a small pilot study to calibrate thresholds using the formula:

```
threshold = max(μ - 2σ, FLOOR)
```

### Freeze Methodology

After reviewing pilot results:

```bash
intrinsic-tests freeze
```

This transitions the suite from `PILOT` → `FREEZE` → `LOCKED` state, permanently freezing the methodology.

### Run Full Test Suite

```bash
intrinsic-tests main
```

Results are saved to `outputs/main_YYYYMMDD_HHMMSS/`.

## Test Details

| Test | Property                  | Metric                        | Negative Control              |
|------|---------------------------|-------------------------------|-------------------------------|
| 1    | Paraphrase Invariance     | Cosine similarity (embeddings)| Semantic alteration (negation)|
| 2    | Serving Determinism       | Exact match rate              | Temperature=0.7               |
| 3    | Context Irrelevance       | Answer equivalence            | Contradictory context         |
| 4A   | Self-Consistency (temp=0) | Exact match rate              | Non-equivalent questions      |
| 4B   | Self-Consistency (temp>0) | Majority cluster size         | Contradictory premises        |
| 5    | Order Invariance          | Jaccard similarity            | Ordered operations            |

## Repository Structure

```
├── config/           # Configuration + prompt datasets
├── schemas/          # JSON Schema validation
├── docs/             # Documentation + preregistration
├── src/intrinsic_tests/  # Source code
└── outputs/          # Test results (generated at runtime)
```

## CLI Commands

### Pilot Run
```bash
intrinsic-tests pilot [--n-prompts N]
```

Run pilot calibration with N prompts per test (default: 5).

### Freeze Methodology
```bash
intrinsic-tests freeze
```

Permanently lock the methodology after reviewing pilot results.

### Main Run
```bash
intrinsic-tests main [--tests TEST1,TEST2,...]
```

Run the full test suite. Optionally specify which tests to run.

### Show Info
```bash
intrinsic-tests info
```

Display current suite status and configuration.

## Configuration

Edit `config/intrinsic_suite.yaml` to customize:

- Model settings (provider, model ID, temperature)
- Test parameters (n_prompts, thresholds)
- Instrument settings (embedding model, extractor)
- Output and logging options

## Custom Prompts

Add your own prompts to `config/prompts/`:

- `test1_base.jsonl` - Base prompts for paraphrase test
- `test1_paraphrases.jsonl` - Paraphrases and negative controls
- `test2_prompts.jsonl` - Prompts for determinism test
- `test3_synthetic.jsonl` - Context variation prompts
- `test4_synthetic.jsonl` - Self-consistency prompts
- `test5_synthetic.jsonl` - Order invariance prompts

## Development

This suite was built using the Research Assistant Charter v3, which enforces:

- **Quality Gates** (G1-G6): Numeric thresholds, bounded scope, operational definitions
- **Evidence Hierarchy** (E1-E5): Explicit evidence levels for all claims
- **Productive Skepticism**: Systematic exploration of alternatives and failure modes

**Note:** You don't need to adopt this charter to use the suite – it's our development methodology, not a requirement for users.

## Citation

```bibtex
@software{intrinsic_llm_tests_2026,
  title = {Intrinsic LLM Test Suite: Preregistered Black-Box Tests},
  author = {Bilyeu, Justin},
  year = {2026},
  url = {https://github.com/justindbilyeu/Fold-Engine-Intrinsics},
  version = {0.1.0}
}
```

## License

MIT License – see [LICENSE](LICENSE) for details.

## Support

- **Issues**: https://github.com/justindbilyeu/Fold-Engine-Intrinsics/issues
- **Documentation**: See [docs/](docs/) directory

## Next Steps

1. Run `intrinsic-tests pilot` to calibrate thresholds
2. Review pilot results in `outputs/pilot_*/`
3. Run `intrinsic-tests freeze` to lock methodology
4. Run `intrinsic-tests main` to execute full suite
5. Review results in `outputs/main_*/`

For detailed usage instructions, see [docs/USAGE.md](docs/USAGE.md) (coming soon).

## Acknowledgments

Built with:
- Anthropic Claude API
- sentence-transformers
- Pydantic
- Click

---

**Status:** DRAFT (v0.1.0) – Methodology will be locked after pilot validation
