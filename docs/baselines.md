# Paper baseline experiments

The release contains the baselines in the final paper. Packet methods use model-service IP/TCP packet metadata. The log-assisted methods use independent enrollment material, loading and file-read scores, and shared-gate calibration.

| Method | Input and selection | Archived 30-candidate accuracy |
| --- | --- | --- |
| AgentPrint | Directional packet/byte time bins, RF-CNN, three validation-selected configurations | 42.59% |
| k-Fingerprinting | 175 statistics, three validation-selected random forests | 29.66% |
| DF | 5,000 packet directions, three configurations | 30.54% |
| Tik-Tok | 5,000 directions and times, three configurations | 32.52% |
| NetCLR | First 5,000 directions, 402 pretraining epochs, two fine-tuning rates | 32.11% |
| NetCLR + k-NN | Select pretrained/fine-tuned encoder and k=1/3/5 on validation | 28.98% |
| Oscar | First 10,000 directions, author loss and sample/proxy banks | 29.25% |
| Adapted STAR | TLS records and logs, archived inner-validation setting, shared-gate calibration | 80.20% |
| Direct alignment dual encoder | Numeric traffic/log sequences, archived inner-validation setting | 86.33% |
| SkillLeak | Final method | 95.85% |

These results pool the same 1,470 held-out seen queries. The separate 45-candidate setting yields 92.86% seen and 86.97% unseen accuracy for SkillLeak.

## Installation and upstream sources

    python -m pip install -e ".[test,baselines]"
    python -m skillleak baseline-sources --output third_party

The downloader checks exact hashes in configs/baselines/upstream-sources.json. It retrieves definitions from author repositories and Oscar's Zenodo artifact. Downloaded code stays in the ignored third_party directory. See [source attribution](../THIRD_PARTY.md). Previously downloaded files may be placed at the declared paths with the same checksums. Hash verification does not grant redistribution rights.

## Packet input format

The numerical SkillLeak dataset provides TLS records and log-derived targets. One TLS record can span multiple packets. Packet baselines require IP/TCP observations rather than TLS records.

Provide a JSON manifest containing known/unseen class lists, names, and rows with id, label, prompt_sha256, fixture_sha256 and packet_file. Each packet_file is relative to the manifest directory. Its NPZ contains an N-by-3 array named packets with columns [relative_seconds, direction, IP_packet_bytes]. Direction 0 is upload and 1 is download. Preserve all selected model-connection packets in chronological order, including IP byte counts. Addresses and payload contents are unnecessary.

Use the corresponding grouped assignment with known, unseen, bucket_by_id and component_by_id. The paper has 45 classes and 2,130 rows. Task IDs in the manifest and assignment must agree.

    python -m skillleak baseline-prepare --manifest /path/to/packets/manifest.json --folds /path/to/packets/grouped-folds.json --sources third_party --output outputs/baseline-inputs
    python -m skillleak baseline --method agentprint --prepared outputs/baseline-inputs --output outputs/baselines
    python -m skillleak baseline --method kfp --prepared outputs/baseline-inputs --output outputs/baselines
    python -m skillleak baseline --method df --prepared outputs/baseline-inputs --output outputs/baselines
    python -m skillleak baseline --method tiktok --prepared outputs/baseline-inputs --output outputs/baselines
    python -m skillleak baseline --method netclr --prepared outputs/baseline-inputs --output outputs/baselines
    python -m skillleak baseline --method oscar --prepared outputs/baseline-inputs --output outputs/baselines

The default runs folds 0–4. Add --folds 0 for one fold. Preparation reads no execution logs or numeric log targets. Prefix and uniform inputs stay separate. MTAM counts all packets before merging 1,800 bins to 600.

After all folds finish, aggregate the newly generated predictions:

    python -m skillleak baseline-summary --root outputs/baselines --output outputs/baselines/summary.json

AgentPrint/DF/Tik-Tok first fit T0 on the archived schedule, then compare T0/T1/T2 using validation macro-F1. Original T0 wrappers also write diagnostic test scores; selection does not read them. A local JSON ledger records the finite trials. Settings are in configs/baselines/paper-settings.json.

NetCLR fits augmentation distributions only on training traffic. Oscar retains burst exchange and two passes of merged training traces, synchronizes network/proxy checkpoints, and selects k using validation. NetCLR + k-NN is an explicit retrieval adaptation.

## Log-assisted baselines

Prepare the numerical dataset and train the shared loading/reference modules using [reproduction.md](reproduction.md), then run:

    python -m skillleak baseline --method star --data /path/to/prepared-data --work /path/to/method-work --output outputs/baselines
    python -m skillleak baseline --method dual --data /path/to/prepared-data --work /path/to/method-work --output outputs/baselines

These commands refit the published setting selected by the historical inner-validation search. They do not repeat that search. The archived search compared four learning-rate/temperature settings and four fusion weights; its selected options and search definition are documented in [experiments.md](experiments.md).

Each of three members uses traffic from 20 seen classes. Training-role logs from all candidates supply references. These two baselines use traffic references for seen classes and logs for unseen classes. Their gate is selected and fitted using only seen validation traffic. SkillLeak uses log references for both groups.

The STAR adapter replaces website profiles with numeric logs and adjusts traffic fields for Skill TLS records. It preserves the paper's adapted convolutional/Transformer architecture and contrastive objectives.

## Verification scope

The export preserves 130 fitting/scoring definitions. Verification covers imports, features, group isolation, neural forward passes and real-data inference. All 550 fold-0 queries reproduce the archived top predictions for all 14 score/view variants. Score differences stay within previously measured model-reload drift. This update does not repeat five-fold training. New predictions stay separate from the archived paper results.
