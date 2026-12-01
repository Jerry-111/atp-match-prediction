# Historical UTR integration readiness

Status: **awaiting historical UTR data**. No UTR model was trained.

Prepared 15,008 player/cutoff requests for all 7,504 development matches in 2021–2023. The request file contains identities and cutoffs, not match outcomes. Each cutoff is tournament start minus 21 days.

`ratings_template.csv` defines the expected import columns. `manifest_template.json` intentionally has false/empty attestations; complete them from actual source evidence, not assumptions. Neither file contains real UTR observations.

After acquiring a suitable export, run from the repository root:

```sh
.venv/bin/python -m scripts.check_utr --ratings /path/ratings.csv --manifest /path/manifest.json --output /tmp/utr-comparison
```

Output must be a new directory. The runner fits one UTR-difference coefficient against the fixed opening-odds baseline, with exact fallback when either rating or the quote is absent. It evaluates fixed 2022 and 2023 cohorts. No 2024–2025 targets can be loaded by this runner.
