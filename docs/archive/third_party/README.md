# Third-party provenance for the archived foundation experiment

The archive retains both the project's fitted Round 7 foundation inference bundle and the separate upstream checkpoint. These have different roles; neither file was retrained or rewritten for archival delivery.

| Archive path | Role | Bytes | SHA-256 |
|---|---|---:|---|
| `results/round7/foundation/frozen_models.joblib` | Project experiment artifact: six final context learners, their fitted state, the earlier R5 inference bundle, fixed mixtures and frozen selection | 2,639,210,104 | `952eb8794802bf220a1a9ff63f8e3776039bb4a5379056bad497bedd30f02116` |
| `results/round7/foundation/checkpoints/tabicl-classifier-v2-20260212.ckpt` | Upstream TabICLv2 classifier checkpoint, used without gradient fine-tuning | 110,368,038 | `bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0` |

Both local files were hashed again on 2026-11-29 and matched the existing [independent artifact audit](../../../results/round7/foundation/artifact_audit.json). The bundle's size does not make it merely a download cache: its fitted context and conventional models belong to the recorded experiment. The separate checkpoint could also be obtained using the existing [hash-checking setup script](../../../scripts/setup_foundation_round7.py), but it is included in this complete archive.

## Checkpoint source and recorded license

The original local `results/round7/foundation/checkpoints/manifest.json` records:

- Repository: [jingang/TabICL](https://huggingface.co/jingang/TabICL).
- Fixed revision: `4dcd344ece2c00be9e831fdd35bed57b5ad83e19`.
- File: `tabicl-classifier-v2-20260212.ckpt`.
- [Pinned download URL](https://huggingface.co/jingang/TabICL/resolve/4dcd344ece2c00be9e831fdd35bed57b5ad83e19/tabicl-classifier-v2-20260212.ckpt).
- Recorded model-card license: **BSD-3-Clause**.
- Recorded synthetic pretraining source: [TabICLv2 manuscript, Section 5](https://arxiv.org/html/2602.11139v1#S5).

The pre-existing [Round 7 protocol](../../research/round7_foundation.md) independently records that model-card declaration, revision and checkpoint hash. This archival check used those existing records; it did not download a new checkpoint or obtain a fresh model card. No separate saved checkpoint-specific license text or full model-card snapshot was found in the foundation artifact directory. The original manifest remains unchanged and is retained in the archive.

## Original installed-package license

[tabicl-LICENSE.txt](tabicl-LICENSE.txt) is an exact byte copy of the installed `tabicl==2.2.0` distribution's original license file:

```text
.venv-foundation/lib/python3.12/site-packages/tabicl-2.2.0.dist-info/licenses/LICENSE
```

The source file is 12,996 bytes, SHA-256 `c959a1db8bc4b2f41c315a9b077c822372a4a84e1a83636bdb962715aaae6874`. Its main notice is BSD 3-Clause, copyright 2025 Soda team @ Inria. It also contains an Apache 2.0 section for the package's `src/tabicl/forecast` code derived from TabPFN-TS. The complete original file is preserved rather than removing that section; the Round 7 experiment used the classifier interface.

The package license copy documents the installed software distribution. The checkpoint's BSD-3-Clause declaration is separately evidenced by the original manifest and protocol above. This note does not replace either record or make a new rights determination.

The pinned environment is available through [requirements-foundation.txt](../../../requirements-foundation.txt) and its [resolved dependency snapshot](../../../results/round7/foundation/dependencies.txt). Virtual environments, installed package caches and bytecode are reproducible dependencies rather than experimental results and are not needed in the result archive.
