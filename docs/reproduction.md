# Main-method reproduction

## Experiment definition

- Candidate library: 45 Skills, with 30 traffic-seen and 15 traffic-unseen classes.
- Observations: complete-task model-service traffic; task boundaries and relevant service connections are supplied by the capture setting.
- Main protocol: five grouped folds, with every task evaluated exactly once.
- Independent outer-training logs from all candidates may support log-side fitting and registration. Traffic fitting uses only permitted seen-class training tasks. Fusion calibration uses only permitted seen-class calibration tasks.
- The classifier receives no query log, teacher, label, candidate identity flag or seen/unseen flag.
- Metrics: Top-1 accuracy for each group, class-average accuracy, harmonic means, macro-F1 over the complete candidate set, and Top-3 accuracy. Top-1 ties select the first candidate in fixed candidate order.

## Training sequence

`train --stage prepare` uses the frozen external grouped assignment, reconstructs training-role log observations, and writes isolated fold inputs under `work/base/foldK/`.

`train --stage all` performs these stages serially:

1. **Base representation:** three committee members, log/traffic numerical mappings and four sequence branches; fixed member class lists and iteration counts are in `configs/member-budgets.json`.
2. **Base supporting modules:** relation features, reply-distribution correction, initial/final readout, three replay estimators, task loading measurement, reference catalog/read likelihood, and base/normalized/joint verifier fitting.
3. **Calibration:** continue the log-side readout and fit bounded shared gains using the allowed known-class calibration role. No test prediction is used to select the gate.
4. **Enrollment encoders:** 600 steps per branch, preserving prior representations while aligning paired traffic/log embeddings and same-class references.
5. **Sequence decoder:** 600 steps on all allowed seen-class training traffic; bidirectional sequence residual predicts corrections in shared log coordinates.
6. **Matched-log projection:** 600 steps per member; project registration coordinates toward the frozen decoder and export gallery vectors through enrollment branches.
7. **Current-token verifier:** continue the normalized verifier for 600 steps on cross-group positive and hard-negative reference pairs.

`--stage base`, `calibration`, `enrollment`, `decoder`, `matched-logs`, or `verifier` can execute an individual stage after its dependencies exist. Do not modify a completed output tree for a different experiment; use another `--work` directory. The underlying base stages record input/ancestor hashes.

The three shared members, the decoder and enrollment/log projections, loading/reference likelihoods, current local verifier, readout and fusion gate are all part of the final method. They are not separate alternative algorithms. Internal source filenames retain versioned development names only to preserve checkpoint compatibility.

## Checkpoint layout

```text
work/
  base/foldK/
    event-inputs.joblib
    aligned-inputs.joblib
    execution/main-bank.joblib
    physical/{precise,causal,causal-args,task}/...
    reference/...
    verifier/joint/verifier.joblib
  calibration/foldK/{native-head-final,reliable_native}.joblib
  enrollment/foldK/memberJ/{quantity,process,morphology,context}/model.joblib
  decoder/foldK/memberJ/model.joblib
  matched-logs/foldK/memberJ/all30/{model.joblib,native-embeddings.npz}
  verifier/foldK/training-tokens.joblib
  verifier/foldK/current_tokens_continue/model.joblib
```

The five example model configurations resolve to this layout. Full method inference needs every dependency, including the reference bank; one neural weight file is not sufficient.

## Software

The paper's archived CUDA environment used Python 3.12.10, PyTorch 2.14.1+cu130, NumPy 2.3.5, SciPy 1.18.1, scikit-learn 1.9.1 and joblib 1.6.0. Install a PyTorch CUDA build supported by the available GPU. The commands set two PyTorch CPU threads and disable TF32 for CUDA matrix multiplication/cuDNN, matching the archived entry points.

The source export removes unrelated standalone CLIs and substitutes configurable paths. Mathematical kernels retain the implemented formulas and fixed budgets. The publication checkout has import/feature/metric/network smoke tests; its newly consolidated full training driver has not been rerun end to end. The one-query real-data smoke check verifies the released inference path separately. The dataset and checkpoint files are external to this code-only repository.
