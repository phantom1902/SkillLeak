# Final paper experiments

## Grouped protocol

45 candidate skills, 2,130 executions and 796 connected prompt/file groups. Thirty classes supply training traffic; fifteen do not. In fold K, the test bucket is K, validation is (K+1)%5, and the other three buckets train the models. Training-role logs from all classes can be enrolled. Each execution supplies one out-of-fold prediction.

The data package provides the task assignment because identifiers must match its anonymous manifest. configs/grouped-protocol.json defines roles and configs/member-budgets.json fixes the three 20-class subsets. Train-data preprocessing and query restrictions are enforced by the method.

## Archived results

    python -m skillleak paper-tables --output outputs/paper-tables

This exports verified archived results without training. results/paper-tables.json includes closed30, generalized45, folds, paired, near_length and ablation. The same frozen model gets 1,409/1,470 correct with 30 candidates, and 1,365/1,470 seen plus 574/660 unseen with 45 candidates.

## Baseline selection

AgentPrint/k-Fingerprinting/DF/Tik-Tok compare T0/T1/T2 on fold-local validation macro-F1. NetCLR compares two fine-tuning rates and chooses pretrained/fine-tuned embeddings with k=1/3/5. Oscar selects a synchronized model/proxy checkpoint by validation loss and then k=1/3/5/10/20/30.

The archived STAR/direct-alignment inner search compares learning rates 0.0003/0.001, temperatures 0.1/0.07 and fusion weights (E,L,R) of (0.6,0.4,0), (0.6,0.4,0.15), (0.8,0.2,0.15) and (0.6,0.2,0.15). Its inner 20/10 split contains only the thirty seen classes. paper-settings.json preserves the selected option. The public baseline command fits that fixed option and repeats seen-validation gate selection.

## Frozen score and view removals

    python -m skillleak ablation --data /path/to/prepared-data --work /path/to/method-work --output outputs/ablation

Add --folds 0 for one fold or --scores-only for E/L/R/V controls. Networks remain frozen. The original gain predictor recomputes scores for modified evidence, without refitting.

E-only, L-only, E+L, R/V removal and terminal E/L removal retain the original verifier evidence. The two rescore controls also reselect the top five and rerun verification. View removal suppresses its global, relation, readout and verifier comparisons while retaining original physical L/R observations. These are frozen inference-path controls, distinct from separately retrained feature-deletion models.

Use the complete fold in its original order for archived view controls. Zeroing a view makes some covariance terms theoretically zero; float32 rounding and the signed square-root transform make their encodings sensitive to batch shape. A one-query view-removal call can therefore differ from the original 64-row batches. The public ablation command preserves the complete fold. The release check reran all 550 fold-0 queries and all 14 variants, reproducing every archived top prediction. Small score differences remained within the previously measured reload drift of about 0.0000346.

## Paired uncertainty and similar-length analysis

The paired_groups function in skillleak.experiments resamples whole input groups within each skill. It reports ordinary 95% and Bonferroni-adjusted intervals for four paired comparisons.

For instruction length b_i, minimize abs(log1p(b_i)-log1p(b_j)) over other candidates. Each fold's seen-class distance tertiles define near/middle/far groups. All candidates still compete. The archived groups contain 882/534/714 queries. Among the nearest 882, loading alone gets 323 right, direct alignment gets 651 and SkillLeak gets 794.

## Replay and cost

All 2,130 reloaded top predictions agree with the archive. One raw capture per class in fold 0 also agrees with cached features. Archived median full-capture processing is 1.626 seconds and P95 is 2.189 seconds on an RTX 5060 Laptop. These serial measurements include parsing and feature extraction.

Use extract/infer/main/evaluate to produce new predictions. Each fold requires the complete checkpoint and bank dependency set specified in its model configuration. Raw captures and model files are external inputs.
