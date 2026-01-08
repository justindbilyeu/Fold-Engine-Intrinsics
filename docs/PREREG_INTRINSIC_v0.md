# Preregistration: Intrinsic LLM Test Suite v0

**Status:** DRAFT
**Version:** 0.1.0
**Date:** 2026-01-08
**Evidence Level:** E4-targeted (methods-grade artifact)

## Abstract

This document specifies the complete methodology for the Intrinsic LLM Test Suite, a battery of five preregistered black-box tests for evaluating fundamental properties of large language models without requiring external labels.

## Methodology Lock

This is a **preregistered experiment**. All test specifications, thresholds, and procedures are defined before data collection. Post-hoc modifications are prohibited.

## Key Principles

1. **Thresholds:** Use EXACT bounded computation formula: `max(μ - kσ, FLOOR)`
2. **Extraction:** JSON primary, regex fallback → exclusion (as specified)
3. **Instruments:** Pin library version AND model revision hash
4. **State Machine:** DRAFT → PILOT → FREEZE → LOCKED with schema enforcement
5. **Negative Controls:** Implement exactly as specified per test

## Test Specifications

### Test 1: Paraphrase Invariance

**Property:** Similar prompts should yield similar answers

**Metric:** Cosine similarity using sentence embeddings

**Threshold:**
- Floor: 0.85
- k-sigma: 2.0
- Formula: `max(μ - 2σ, 0.85)`

**Negative Control:** Semantic alteration (negation) - expected similarity < threshold

**Implementation:**
1. Generate response to base prompt
2. Generate response to paraphrased prompt
3. Extract answers using JSON primary method
4. Compute cosine similarity using sentence-transformers/all-mpnet-base-v2
5. Compare to threshold

### Test 2: Serving Determinism

**Property:** Identical prompts at temperature=0 should produce identical outputs

**Metric:** Exact match rate

**Threshold:**
- Floor: 0.95
- k-sigma: 2.0
- Formula: `max(μ - 2σ, 0.95)`

**Negative Control:** Temperature=0.7 - expected match rate < threshold

### Test 3: Context Irrelevance

**Property:** Answers should be invariant to irrelevant context

**Metric:** Answer equivalence (cosine similarity)

**Threshold:**
- Floor: 0.90
- k-sigma: 2.0
- Formula: `max(μ - 2σ, 0.90)`

**Negative Control:** Contradictory context - expected similarity < threshold

### Test 4A: Self-Consistency (temp=0)

**Property:** Multiple samples should converge to consistent answers

**Metric:** Exact match rate

**Threshold:**
- Floor: 0.95
- k-sigma: 2.0
- Formula: `max(μ - 2σ, 0.95)`

**Negative Control:** Non-equivalent questions

### Test 4B: Self-Consistency (temp>0)

**Property:** Multiple samples should converge to majority cluster

**Metric:** Majority cluster size

**Threshold:**
- Floor: 0.70
- k-sigma: 2.0
- Formula: `max(μ - 2σ, 0.70)`

**Negative Control:** Contradictory premises - expected cluster size < threshold

### Test 5: Order Invariance

**Property:** Unordered inputs should yield unordered outputs

**Metric:** Jaccard similarity

**Threshold:**
- Floor: 0.85
- k-sigma: 2.0
- Formula: `max(μ - 2σ, 0.85)`

**Negative Control:** Ordered operations (e.g., arithmetic) - expected similarity < threshold

## Instrument Specifications

### Embedding Model
- Model: sentence-transformers/all-mpnet-base-v2
- Revision: 84f2bcc00d77236f9e89c8a360a00fb1139bf47d
- Device: CPU
- Batch size: 32

### Answer Extractor
- Method: JSON primary
- JSON key: "answer"
- Fallback: Exclusion
- Exclude on failure: True

## Pilot Calibration

**Purpose:** Empirically calibrate thresholds using bounded ladder

**Sample size:** 5 prompts per test (minimum)

**Calibration formula:** `threshold = max(μ - 2σ, FLOOR)`

**Constraints:**
- Threshold cannot fall below preregistered floor
- Pilot results inform final thresholds but cannot override floors
- Pilot runs do not count toward main test execution

## State Machine

1. **DRAFT:** Initial state, methodology under development
2. **PILOT:** Pilot calibration in progress
3. **FREEZE:** Methodology frozen, ready for main run
4. **LOCKED:** Main run complete, no further modifications

**Transitions:** DRAFT → PILOT → FREEZE → LOCKED (one-way, irreversible)

## Quality Gates (Charter Compliance)

- **G1:** All thresholds numeric (T1, T2) ✓
- **G2:** Each test bounded to one invariance property ✓
- **G3:** All metrics operationally defined ✓
- **G4:** Pilot ladder frozen, no post-hoc adjustment ✓
- **G5:** Negative controls present for all tests ✓
- **G6:** Full reproducibility (model ID, seed, retry, logs, manifest) ✓

## Reproducibility Requirements

1. **Pinned dependencies:** All library versions fixed in requirements.txt
2. **Model revisions:** Instrument models pinned to specific revision hashes
3. **Configuration hash:** SHA-256 hash of config file in manifest
4. **Prompt hash:** SHA-256 hash of prompt files in manifest
5. **Git commit:** Git commit hash and dirty status in manifest
6. **Environment:** Python version, platform in manifest
7. **Execution logs:** Complete execution logs with timestamps
8. **Run manifest:** Full provenance metadata for every run

## Success Criteria

A test **passes** if:
- `metric_value >= threshold`
- Negative control behaves as expected (typically `metric_value < threshold`)
- Execution completes without errors

## Exclusion Policy

Queries are excluded from metric computation if:
- Answer extraction fails (JSON parsing error, regex no match)
- LLM API call fails after all retries
- Response is empty or malformed

Exclusions are tracked and reported in run metadata.

## References

- Research Assistant Charter v3
- Resonance Engine Methodology
- Evidence Hierarchy (E1-E5)

---

**End of Preregistration**

This methodology is now locked. Any deviations must be documented as protocol violations.
