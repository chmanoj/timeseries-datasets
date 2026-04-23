# timeseries-datasets

Synthetic time-series generators for TSFM pretraining — research materials,
vendored source code, and an implementation plan.

## What's here

- [`PLAN.md`](PLAN.md) — implementation plan for six synthetic-data generators
  (TimesFM prior, ForecastPFN, Chronos-2 TSI, Chronos-2 TCM, TSMix,
  DoppelGANger per-GIFT-Eval-dataset).
- [`sources/`](sources/) — all research materials: papers, blog articles,
  vendored source files, and per-method `notes.md` with algorithm summaries.
  Nothing in here is modified upstream code's behavior — it's read-only
  reference material.

## Why

The user already runs Chronos **KernelSynth** + **Morpheus-HMM** synth (on top
of KernelSynth) + the **GIFT-Eval pretrain** dataset as their TSFM pretraining
corpus. This repo adds six complementary synthetic pipelines pulled from the
top-ranked models on the
[GIFT-Eval leaderboard](https://huggingface.co/spaces/Salesforce/GIFT-Eval):

| Generator      | Origin       | Role                                                      |
|----------------|--------------|-----------------------------------------------------------|
| TimesFM prior  | Google       | Cheap sine-mixture with activation gates                  |
| ForecastPFN    | Abacus.AI    | Multiplicative trend × seasonality × Weibull noise        |
| Chronos-2 TSI  | AWS          | Compositional trend + seasonality + irregularity          |
| Chronos-2 TCM  | AWS          | Random-DAG temporal causal model (multivariate)           |
| TSMix          | AWS (Chronos)| Dirichlet convex-mixup of real series                     |
| DoppelGANger   | Gretel / UIUC| Per-dataset GAN trained on GIFT-Eval test split           |

## Structure

```
sources/
├── timesfm/          # paper + 2 blogs + notes (no public generator code)
├── forecastpfn/      # paper + vendored code (8 files) + notes
├── chronos2/         # paper v1 + paper v2 + 3 blogs + KernelSynth code + notes
├── tsmix/            # paper-verbatim reference impl + notes (no public code)
├── doppelganger/     # vendored gretel PyTorch port + blog + notes (paper at arxiv.org/abs/1909.13403)
├── gift-eval/        # paper + blog + loader code + datasets.yaml + notes
└── references/       # Bahrpeyma 2021 (for TSI), Runge 2023 (for TCM)
```

Every `notes.md` contains:
- Upstream commit hash + file paths (provenance).
- Algorithm summary paraphrased from the paper.
- For generators without public code: a minimal numpy pseudocode stub.
- Dependencies and any offline-porting gotchas.

## Next steps

See [`PLAN.md`](PLAN.md) for the full implementation roadmap. The repo is
designed to be cloned on an **offline / air-gapped** machine — everything
needed is vendored here.
