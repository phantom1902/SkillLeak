# Baseline sources and adaptations

Upstream materials retain their authors' licenses and conditions. Downloaded sources are verified against configs/baselines/upstream-sources.json.

| Baseline | Source | Adaptation |
| --- | --- | --- |
| AgentPrint | Zhang et al., arXiv:2510.07176 | Packet/byte time bins and RF-CNN with Skill output classes |
| RF backbone | https://github.com/robust-fingerprinting/RF | agentprint_rf.py retains the original attribution |
| k-Fingerprinting | https://github.com/jhayes14/k-FP | Python 3 compatibility and equivalent per-second counting |
| DF | https://github.com/deep-fingerprinting/df | PyTorch port and 30-class head |
| Tik-Tok | https://github.com/msrocean/Tik_Tok | Direction/time input and DF-style network |
| STAR | https://github.com/2654400439/STAR-Website-Fingerprinting | Numeric logs replace website profiles |
| NetCLR | https://github.com/SPIN-UMass/Realistic-Website-Fingerprinting-By-Augmenting-Network-Traces | Pinned author notebook definitions |
| Oscar | https://doi.org/10.5281/zenodo.13383332 | Author DF/MultiLoss with Skill input and sample/proxy retrieval |
| Direct alignment dual encoder | Project comparison baseline | Separate traffic/log encoders with direct alignment |

NetCLR is pinned to c53ca10df0cad6bd5c8b27301a10dcc464278187. Oscar is pinned to its archive checksum. DF/Tik-Tok ports and the RF adaptation are the implementations used in the archived experiments.

configs/baselines/source-export.json records original and released adapter hashes. The export removes historical run/report wrappers and replaces a private experiment-ledger package with a local finite-trial ledger. Fitting, selection and scoring kernels remain.
