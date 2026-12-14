# SkillLeak

Log-assisted identification of Agent Skills from encrypted model-service traffic.

This repository provides **SkillLeak and the final paper experiments**, including traffic/log feature processing, training, fingerprint-bank construction, inference, eight baseline families, frozen score/view ablations, and verified result tables.

## Method

1. Learn numerical correspondences between paired encrypted-traffic observations and execution logs.
2. Encode independent registration logs into a multi-reference Skill bank.
3. For a query, combine execution matching **E**, instruction-loading compatibility **L**, reference-read compatibility **R**, and local verification **V** using a shared query-level fusion model.

Inference uses encrypted traffic as the query and independent execution logs as references. Traffic-unseen Skills are registered through logs and package information, with their traffic held out from fold-specific fitting and calibration.

The main experiment evaluates 45 candidate Skills and 2,130 unique task queries using five grouped folds. Thirty classes are traffic-seen and fifteen are traffic-unseen; both compete in the same candidate library. The paper reports **92.86% seen accuracy**, **86.97% traffic-unseen accuracy**, and **89.62% macro-F1**.

## Installation

Use Python 3.12 and CUDA-enabled PyTorch for neural training and inference. Install the PyTorch build for your GPU, then:

```bash
python -m pip install -e ".[test]"
python -m skillleak --help
```

For raw PCAP extraction, install `tshark` and add it to `PATH`.

## Layout

```text
src/skillleak/
  api.py           Public query interface and portable model configuration
  training.py      Fixed-budget training of the final method
  metrics.py       Seen/unseen, class-average, macro-F1 and Top-3 metrics
  cli.py           Unified command-line interface
  _core/           Model components and feature extraction
configs/
  classes.json           Candidate names and the 30/15 class partition
  grouped-protocol.json  Grouped evaluation protocol
  member-budgets.json    Fixed committee memberships and training budgets
  fold0.json ... fold4.json  Relative checkpoint paths
docs/              Method, input formats and reproduction instructions
tests/             CPU feature, contract, metric and network smoke checks
```

Internal module and class names preserve checkpoint compatibility. Data and model locations are configurable.

## Data and checkpoints

Data and checkpoints are external inputs. Place the dataset under `data/` and model artifacts under `work/`. [Input formats](docs/inputs.md) describe the traffic records, registration metadata, fold assignment, and prepared caches.

`SKILLLEAK_DATA` and `SKILLLEAK_WORK` can override these locations. Paths inside a model configuration resolve relative to that configuration file; a `../work/` prefix follows `SKILLLEAK_WORK` when it is set.

## Extract and identify one query

TLS record inputs are NPZ files containing a numeric `records` array with columns `[timestamp_seconds, direction, record_length_bytes, anonymous_connection_index]`; direction 0 is upload and 1 is download.

```bash
python -m skillleak extract --records /path/to/query.npz --output outputs/query.joblib
python -m skillleak infer --config configs/fold0.json --features outputs/query.joblib --output outputs/query.npz
```

For a raw capture, provide the model-service hostname to select its connections:

```bash
python -m skillleak infer --config configs/fold0.json --pcap /path/to/query.pcapng --model-host model.example.org --output outputs/query.npz
```

Inference exports a normalized 1,920-dimensional neural embedding and scores for all 45 candidates. E/L/R/V fusion determines the final ranking.

## Train and run the main experiment

After preparing the inputs, run each fold serially:

```bash
python -m skillleak train --fold 0 --stage prepare --data /path/to/data --work /path/to/work
python -m skillleak train --fold 0 --stage all --data /path/to/data --work /path/to/work
```

Repeat for folds 1–4, then evaluate the final method:

```bash
python -m skillleak main --data /path/to/data --work /path/to/work --output outputs/main
python -m skillleak evaluate --predictions outputs/main/oof.npz --output outputs/main/metrics.json
```

The driver follows the fixed grouped assignment and training budgets. It trains the shared representation, loading and reference modules, enrollment branches, sequence decoder, matched-log projections, and local verifier. Traffic-seen calibration queries select the fusion model. [Reproduction details](docs/reproduction.md) explain the stage order and checkpoint layout.

## Baselines and paper experiments

The final comparisons include AgentPrint, k-Fingerprinting, DF, Tik-Tok, STAR, a direct alignment dual encoder, NetCLR and Oscar. NetCLR is also evaluated with an explicit k-NN fingerprint bank.

    python -m skillleak baseline --help
    python -m skillleak ablation --help
    python -m skillleak paper-tables --output outputs/paper-tables

[Baseline reproduction](docs/baselines.md) documents the inputs, pinned upstream definitions and validation-only parameter selection. [Paper experiments](docs/experiments.md) maps the comparisons, folds, uncertainty intervals, length analysis, ablations and runtime measurements to their results.

Adapters live in src/skillleak/_baselines, settings and checksums in configs/baselines, and final tables in results/paper-tables.json. Packet baselines need IP/TCP packet metadata. TLS records cannot replace these packets without changing the experiment.

## Tests

CPU tests cover module imports, feature extraction, query-input checks, evaluation metrics, and neural forward/backward passes. A real-query smoke test also verified model loading, candidate scores, and embedding output.

```bash
python -m pytest -q
```
