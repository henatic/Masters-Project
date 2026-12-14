# Implementation Plan: Time-Bounded Search and Ranking for a Pretrained Supernet

**Date**: 2026-12-14 | **Spec**: User-provided project objective and scope decisions

## Summary

Implement a practical, time-bounded search and ranking workflow for the existing pretrained VGG19 channel-width supernet. The search will honor user-provided parameter and MAC limits, and accept a candidate only when CIFAR-100 validation top-1 accuracy is within 1 percentage point of the full-width reference baseline. The search budget covers candidate generation, ranking, and candidate evaluation; one-time supernet preparation is outside that budget.

The current VGG path in `network.py` provides dynamically sliced channels and ImageNet convolution-weight initialization, but it does not train a subnet-capable supernet or search its configurations. The current `search.py` targets the separate `EdgeSupernet`. This plan adds a VGG-specific search path rather than silently changing the existing EdgeSupernet workflow.

## Technical Context

**Language/Version**: Python; the repository README records Python 3.7 and PyTorch 1.3.1, while the implementation uses newer torchvision APIs. Confirm the supported runtime before implementation.
**Primary Dependencies**: PyTorch, torchvision, NumPy; reuse existing CIFAR-100 loading and VGG model code where appropriate.
**Storage**: Model checkpoints and candidate results under user-selected output paths; no database required.
**Testing**: Focused Python unit tests for cost/configuration/search behavior, plus CIFAR-100 validation runs.
**Target Platform**: Existing local PyTorch CPU/CUDA environment.
**Performance Goals**: Enforce a user-specified search wall-clock limit; rank and return only candidates meeting both resource constraints and the accuracy floor.
**Constraints**:
- MVP search space is the 16 convolution channel widths in the pretrained VGG19 path.
- Compression constraints are both parameter count and MAC count; numeric limits are user inputs, not assumed defaults.
- Accuracy is CIFAR-100 validation top-1, with a default maximum 1 percentage-point drop from the full-width reference.
- Search-time budget excludes the one-time process of preparing the supernet checkpoint.
- CIFAR-100 test data must not be used to guide search or rank candidates.

## Constitution Check

No project `constitution.md` was supplied or found during the initial repository inspection. The plan follows the explicit scope decisions above, preserves the existing EdgeSupernet search as a separate path, and requires measurable validation rather than assuming that a smaller subnet is accurate enough.

## Applied Guidelines

No matching top-level migration/transformation guideline applies to this PyTorch feature plan.

## Implementation Steps

### Phase 1: Foundational contracts and baseline

#### Step 1.1: Define user-facing constraints and result contract
- **Requirements**: REQ-002, REQ-004, REQ-005, REQ-006
- **Description**: Define a VGG search CLI/config contract for required maximum parameters, maximum MACs, and search wall-clock seconds; include seed, validation budget, and accuracy-drop limit. Define units, validation of invalid inputs, and a machine-readable result format. A finished search must report whether a compliant candidate was found; it must not report an infeasible candidate as a success.

#### Step 1.2: Create a leakage-safe accuracy baseline
- **Requirements**: REQ-003, REQ-006
- **Description**: Establish deterministic CIFAR-100 train/validation/test partitions. Measure and persist the full-width reference model's validation top-1 using the same preprocessing and evaluation path used for candidates. Derive the default accuracy floor as reference top-1 minus 1 percentage point. Keep the test split for final, post-selection reporting only.

### Phase 2: Prepare and measure the pretrained VGG supernet

#### Step 2.1: Prepare a reusable CIFAR-100 VGG supernet checkpoint
- **Requirements**: REQ-001, REQ-003
- **Description**: Add a dedicated supernet preparation path that initializes convolution weights from pretrained VGG19, adapts the classifier to CIFAR-100, and trains shared weights so multiple channel-width configurations can be evaluated meaningfully. Save the maximum-width weights, model metadata, normalization, seed, and baseline metrics. This one-time preparation is explicitly outside the search timer.

#### Step 2.2: Validate channel configurations and resource estimators
- **Requirements**: REQ-001, REQ-002
- **Description**: Define legal width choices for all 16 VGG convolution layers and validate that each candidate is structurally executable. Implement or correct exact parameter and MAC estimators for a candidate and cross-check their outputs against instantiated subnet modules. Keep model-size units distinct from parameter count.

### Phase 3: Search and ranking under constraints

#### Step 3.1: Generate only resource-feasible candidates
- **Requirements**: REQ-002, REQ-005
- **Description**: Add a VGG-specific candidate generator that searches the 16-layer width space, uses deterministic seeding, and rejects configurations exceeding either user-specified resource limit before expensive accuracy evaluation. Record the generated configuration and estimated costs.

#### Step 3.2: Implement a time-aware, multi-fidelity ranker
- **Requirements**: REQ-003, REQ-004, REQ-005
- **Description**: Rank feasible candidates using a measured low-cost validation proxy, then spend full-validation effort on the most promising candidates. Track elapsed wall time and stop candidate work at the configured budget while preserving the best fully evaluated candidates. Compare the ranker's selections with random and existing evolutionary-search baselines under equal time budgets before selecting the final ranking policy.

#### Step 3.3: Enforce acceptance and return explicit outcomes
- **Requirements**: REQ-003, REQ-004, REQ-005, REQ-006
- **Description**: Accept candidates only if both resource caps are met and validation top-1 is no more than 1 percentage point below the full-width reference (or the user-provided stricter threshold). Rank accepted candidates by validation accuracy, using lower resource cost as a tie-breaker. If none qualify before timeout, return a clear no-feasible-candidate outcome with the best evaluated alternatives and their violations.

### Phase 4: Export and validate the selected architecture

#### Step 4.1: Export a compact subnet artifact
- **Requirements**: REQ-001, REQ-006
- **Description**: Export the selected width configuration as a deployable compact VGG model, copying only active convolution and classifier weights rather than saving the full supernet checkpoint. Verify that the compact model's logits match the corresponding dynamically sliced subnet within numerical tolerance.

#### Step 4.2: Benchmark, document, and reproduce the workflow
- **Requirements**: REQ-004, REQ-005, REQ-006
- **Description**: Run repeated, seeded comparisons against random and evolutionary baselines using the same checkpoint, validation split, and wall-clock budget. Report feasible-candidate rate, best validation accuracy, parameters, MACs, search time, and final held-out test accuracy. Document checkpoint preparation, command usage, input units, output schema, and known limitations in `README.md`.

## Project Structure

```text
train_vgg_supernet.py       # one-time pretrained/shared-weight supernet preparation
search_vgg.py               # VGG candidate generation, constrained evaluation, ranking
export_vgg.py               # compact selected-subnet export and equivalence check
reward.py                   # validated/reused VGG parameter and MAC calculations
tests/
  test_vgg_cost.py          # resource-estimator and configuration checks
  test_search_vgg.py        # constraint, ranking, timeout, and result-contract checks
run_search_benchmarks.py    # equal-budget reproducible algorithm comparisons
README.md                   # updated objective, workflow, and usage
```

The existing `search.py` and `nas_supernet.py` remain the separate EdgeSupernet path unless later scope explicitly merges them.

## Validation Strategy

- Unit-check legal channel configurations, exact parameter/MAC counts, constraint boundaries, deterministic generation, rank ordering, timeout handling, and explicit infeasible outcomes.
- Verify model-level parameter counts and MAC estimates against instantiated candidate models.
- Confirm the full-width reference and candidate accuracy use the same deterministic CIFAR-100 validation split and transforms; never use the test split during search.
- Verify the search stops candidate evaluation within the configured wall-clock budget, while recording the elapsed time and best completed result.
- Load the compact export and compare its logits against the selected dynamic subnet.
- On the held-out test split, report final accuracy only after selection; compare the exported model against the declared 1 percentage-point baseline criterion.
- Benchmark ranker and baselines under equal search-time budgets and report results over multiple seeds.

## Implementation Tasks

### Phase 1: Foundational contracts and baseline

- [ ] T001 [Plan:1.1] Confirm supported PyTorch/torchvision versions, add validated VGG search CLI arguments and a documented candidate/result schema in `search_vgg.py`, and test invalid constraint inputs in `tests/test_search_vgg.py`.
- [ ] T002 [Plan:1.2] Implement deterministic CIFAR-100 train/validation/test partitioning and full-width baseline measurement in `search_vgg.py`; test split reproducibility and ensure test data is never read by search evaluation in `tests/test_search_vgg.py`.

### Phase 2: Prepare and measure the pretrained VGG supernet

- [ ] T003 [Plan:2.1] Create `train_vgg_supernet.py` to initialize pretrained VGG19 convolution weights, adapt and train the CIFAR-100 classifier/shared weights, and save the checkpoint plus baseline metadata.
- [ ] T004 [Plan:2.2] Implement and unit-test legal width validation and candidate parameter/MAC estimators in `reward.py` and `tests/test_vgg_cost.py`.

### Phase 3: Search and ranking under constraints

- [ ] T005 [Plan:3.1] Implement deterministic candidate generation and parameter/MAC feasibility filtering in `search_vgg.py`; test feasibility boundaries and repeatability in `tests/test_search_vgg.py`.
- [ ] T006 [Plan:3.2] Implement proxy evaluation, shortlist ranking, and full-validation evaluation in `search_vgg.py`; test ranking behavior in `tests/test_search_vgg.py`.
- [ ] T007 [Plan:3.2] Add wall-clock budget enforcement and incremental persistence of evaluated candidates and best-so-far results in `search_vgg.py`; test timeout and resume-safe outputs in `tests/test_search_vgg.py`.
- [ ] T008 [Plan:3.3] Enforce accuracy/resource acceptance rules and return explicit success or no-feasible-candidate results in `search_vgg.py`; test both feasible and infeasible outcomes in `tests/test_search_vgg.py`.

### Phase 4: Export and validate the selected architecture

- [ ] T009 [Plan:4.1] Implement compact subnet extraction and dynamic-versus-compact logit equivalence validation in `export_vgg.py`.
- [ ] T010 [Plan:4.2] Add equal-time benchmark runs in `run_search_benchmarks.py` and document setup, commands, outputs, and limitations in `README.md`.

## Requirement Mapping

| REQ ID | Description | Plan Items | Implementation Evidence |
|--------|-------------|------------|------------------------|
| REQ-001 | Search and export subnet configurations from a pretrained VGG19 channel-width supernet. | 2.1, 2.2, 4.1 | `train_vgg_supernet.py`, `network.py`, `export_vgg.py` |
| REQ-002 | Enforce user-specified parameter-count and MAC limits. | 1.1, 2.2, 3.1, 3.3 | `search_vgg.py`, `reward.py`, `tests/test_vgg_cost.py` |
| REQ-003 | Keep CIFAR-100 validation top-1 within 1 percentage point of the full-width reference by default. | 1.2, 2.1, 3.2, 3.3 | `search_vgg.py`, `train_vgg_supernet.py`, `tests/test_search_vgg.py` |
| REQ-004 | Enforce a user-specified wall-clock budget for search and ranking, excluding supernet preparation. | 1.1, 3.2, 3.3, 4.2 | `search_vgg.py`, `run_search_benchmarks.py`, `tests/test_search_vgg.py` |
| REQ-005 | Improve candidate search/ranking efficiency and select the best compliant candidate. | 1.1, 3.1, 3.2, 3.3, 4.2 | `search_vgg.py`, `run_search_benchmarks.py`, benchmark results |
| REQ-006 | Produce reproducible candidate records, explicit infeasibility outcomes, and a compact selected model. | 1.1, 1.2, 3.3, 4.1, 4.2 | `search_vgg.py`, `export_vgg.py`, `README.md`, benchmark results |

## Open Implementation Decisions

- Numeric parameter and MAC limits are supplied by each search invocation; no project-wide values were provided.
- The exact search/ranking algorithm is to be selected based on the equal-time comparison in Step 3.2, rather than assuming the existing evolutionary algorithm is adequate.
- Confirm the Python, PyTorch, and torchvision versions used for implementation because the README's stated versions and current torchvision APIs may not align.
