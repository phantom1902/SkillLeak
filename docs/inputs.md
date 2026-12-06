# External input formats

## Traffic records

A query record NPZ has one numeric array, `records`, shaped `[records,4]`:

| Column | Meaning |
| --- | --- |
| 0 | Timestamp, seconds; preserve within-trace relative timing |
| 1 | Direction: 0 upload, 1 download |
| 2 | TLS application-record length, bytes |
| 3 | Anonymous connection index within the task |

The extractor groups upload records separated by at most 0.1 s into bursts. It produces at most 128 interaction positions, 115 traffic coordinates per position and a 640-bin directional size distribution. Longer sequences are pooled; shorter sequences have validity masks. Query log coordinates remain zero and any log-derived response teachers remain NaN.

## Data root for training

The fixed training adapter expects the following externally prepared artifacts:

```text
data/
  splits/grouped-folds.json
  pooled/split-manifest.json
  pooled/static-candidates.npz
  balanced/records/<opaque-task-id>.npz
  balanced/aligned-inputs.joblib
  balanced/response-event-map-v5.npz
  interaction/request-context-inputs.joblib
  interaction/record-distribution-inputs/histogram.npz
```

The main manifest contains `names`, `known`, `unseen` and ordered `rows`. Each row identifies its task (`id`), class (`label`), prompt/file group (`group`), original role (`split`), prompt/fixture hashes, and local registration-log/material locations (`run_dir`, `source_root`, `skill`). Those locations must refer to the external dataset, not a developer's original computer.

The grouped assignment contains `seed`, `known`, `unseen`, `bucket_by_id`, `component_by_id` and `source_manifest_sha256`. It must cover all task IDs exactly. Within each class, identical prompt or fixture hashes belong to the same connected component. For fold `k`, bucket `k` is test, bucket `(k+1)%5` is calibration, and the other three are training. The frozen 2,130-task assignment is not shipped with the code.

`request-context-inputs.joblib` holds `(manifest, arrays)` with `flow_x`, `flow_mask`, `native_x`, `native_mask`, and `pairs`. Flow tensors have shape `[tasks,128,115]`; log tensors have shape `[tasks,128,45]`. The fold preparation stage reconstructs log-derived values only for training-role tasks and masks all nontraining logs and teachers. It checks task order and manifest hashes.

`aligned-inputs.joblib` holds `(manifest, arrays, reply, owners, response_histogram)`. `owners` maps reply records to task indices. The separate response-event NPZ has a `step` array. Response observations include global/sequence features, response mass, subsequent request growth and local connection/turn indices. The sparse response histogram has 18,433 possible length coordinates; the interaction histogram has 640 coordinates per position.

These cached artifacts are serialized Python/NumPy/SciPy objects. Use artifacts from a trusted preparation process and the matching software environment.

## Registration logs

Raw-log preparation consumes the archived native Claude Code transcripts associated with each registration run. A run has `session/session_manifest.json`, containing JSONL relative paths and source hashes. Native Skill-fork transcripts are merged with message/context identities preserved. The original fork authorization metadata is retained alongside those runs to identify permitted subtranscripts.

The code repository contains the parser and numerical transformations, not those transcripts. Replacing sensitive strings in a public transcript can change byte-derived observations; preserve the numerical observations used by the experiment and document any separate transcript redaction.

## Prediction arrays

Main evaluation writes `ids`, integer `labels`, and `scores[queries,45]` to `oof.npz`. A standalone inference result additionally contains `embedding[queries,1920]` and `candidate_names`; it does not contain a truth label. The evaluator can read truth from the evaluation NPZ or from a separate CSV with `id,label`.
