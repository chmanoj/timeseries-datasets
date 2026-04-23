# Synthetic Time-Series Data Generation for TSFM Pretraining

Plan for extending the user's existing synthetic-data stack (Chronos KernelSynth
+ Morpheus HMM on top of KernelSynth + GIFT-Eval pretrain) with six
additional generators drawn from the open-source TSFM literature.

## Goal

Build a pretraining corpus for a time-series foundation model (TSFM) that blends:

1. **Existing (already in place):** KernelSynth (Chronos), Morpheus HMM, GIFT-Eval
   pretrain.
2. **New generators (this plan):**
   - **TimesFM sine-mixture prior** — cheap, high-frequency sinusoidal priors
     with activation gates.
   - **ForecastPFN prior** — multiplicative trend × seasonality × Weibull noise,
     multi-cycle sinusoidal harmonics.
   - **Chronos-2 TSI** — compositional trend + seasonality + irregularity
     primitives (more diverse than ForecastPFN's fixed cycles).
   - **Chronos-2 TCM** — random-DAG temporal causal model for multivariate,
     covariate-informed synth.
   - **TSMix (Chronos v1)** — convex Dirichlet mixup of real datasets, augments
     rather than generates from prior.
   - **DoppelGANger (DGAN)** — trained *per-dataset* on the GIFT-Eval test split
     to produce synthetic series that mimic each test dataset's statistics.

Each generator produces univariate (or multivariate where natural) series
written to an Arrow/Parquet format compatible with the user's existing Chronos
pipeline.

## Code status summary

| Generator        | Source code public? | Pulled to `sources/`                                     | Offline action |
|------------------|---------------------|----------------------------------------------------------|----------------|
| TimesFM prior    | **No**              | Paper + 2 blog posts + full numpy pseudocode in `notes.md` | Implement from pseudocode (~100 lines numpy) |
| ForecastPFN      | **Yes**             | 8 files from `abacusai/ForecastPFN@919dda47` under `code/` | Vendor as-is, drop `tensorflow` import from `constants.py` |
| Chronos-2 TSI    | **No**              | Chronos-2 paper + Bahrpeyma 2021 reference paper + algorithm stubs in `notes.md` | Implement from paper + reference; ~200 lines |
| Chronos-2 TCM    | **No**              | Chronos-2 paper + Runge 2023 reference paper + algorithm stubs in `notes.md` | Implement from paper + reference; ~200 lines |
| TSMix            | **No**              | Chronos v1 paper (Algorithm 1) + verbatim numpy reference at `sources/tsmix/code/tsmix_reference.py` | Reference is drop-in; wrap in Arrow writer |
| DoppelGANger     | **Yes**             | 6 files from `gretelai/gretel-synthetics@d0d38665` under `code/timeseries_dgan/` | Vendor as-is; add 3-line error shim |
| GIFT-Eval loader | **Yes**             | Authoritative YAML + loader (`data.py`, `analyzer.py`) + paper + blog | Use directly |

## Repository layout (to build in the offline session)

```
timeseries-datasets/
├── PLAN.md                       # this file
├── README.md
├── pyproject.toml                # uv/pip install of numpy, scipy, torch, pandas, datasets, gluonts[pro]
├── .gitignore                    # exclude data/, .venv, __pycache__, large generated arrow files
├── sources/                      # (already committed) research materials + vendored source files + notes
├── src/
│   └── tsds/                     # the package
│       ├── __init__.py
│       ├── common/
│       │   ├── arrow_writer.py          # thin wrapper around gluonts.dataset.arrow.ArrowWriter (mirrors Chronos format)
│       │   ├── freq.py                  # canonical freq code mapping (10S/5T/10T/15T/H/D/W/M/Q/A) + seconds-per-step
│       │   └── stats.py                 # chunk statistics helpers (mean/std/skew/kurt) for DGAN attributes
│       ├── timesfm_synth/
│       │   ├── __init__.py
│       │   └── generator.py             # new: port from sources/timesfm/notes.md § minimal numpy sketch
│       ├── forecastpfn_synth/
│       │   ├── __init__.py
│       │   ├── generate_series.py       # vendored from sources/forecastpfn/code (tensorflow import removed)
│       │   ├── generate_series_components.py
│       │   ├── series_config.py
│       │   ├── config_variables.py
│       │   ├── constants.py             # TF import stripped
│       │   └── utils.py
│       ├── chronos_tsi/
│       │   ├── __init__.py
│       │   └── generator.py             # new: implement from sources/chronos2/notes.md § TSI stub
│       ├── chronos_tcm/
│       │   ├── __init__.py
│       │   └── generator.py             # new: implement from sources/chronos2/notes.md § TCM stub
│       ├── chronos_multivariatizer/
│       │   ├── __init__.py
│       │   └── generator.py             # new: cotemporaneous + sequential wrappers, take a base_gen callable
│       ├── tsmix/
│       │   ├── __init__.py
│       │   └── generator.py             # new: drop-in from sources/tsmix/code/tsmix_reference.py + Arrow writer
│       ├── dgan/
│       │   ├── __init__.py
│       │   ├── errors.py                # 3-class shim for gretel_synthetics.errors
│       │   ├── timeseries_dgan/         # vendored from sources/doppelganger/code/timeseries_dgan
│       │   │   ├── __init__.py
│       │   │   ├── config.py
│       │   │   ├── dgan.py
│       │   │   ├── structures.py
│       │   │   ├── torch_modules.py
│       │   │   └── transformations.py
│       │   └── train_per_dataset.py     # new: per-GIFT-Eval-dataset train + generate driver
│       └── gift_eval_adapter/
│           ├── __init__.py
│           └── load.py                  # thin wrapper; uses sources/gift-eval/code/data.py style API
├── scripts/
│   ├── generate_timesfm.py              # run TimesFM prior → Arrow
│   ├── generate_forecastpfn.py          # run ForecastPFN prior → Arrow
│   ├── generate_chronos_tsi.py          # run TSI → Arrow
│   ├── generate_chronos_tcm.py          # run TCM (multivariate) → Arrow
│   ├── generate_tsmix.py                # run TSMix over user's existing real corpus → Arrow
│   ├── train_dgan_all.py                # train one DGAN per GIFT-Eval test dataset
│   └── generate_dgan.py                 # sample from trained DGAN → Arrow
├── configs/
│   ├── timesfm.yaml
│   ├── forecastpfn.yaml
│   ├── chronos_tsi.yaml
│   ├── chronos_tcm.yaml
│   ├── tsmix.yaml
│   └── dgan_per_dataset.yaml            # pointers to each GIFT-Eval test dataset + T, stride, epochs
├── tests/
│   ├── test_timesfm.py
│   ├── test_forecastpfn.py
│   ├── test_tsi_tcm.py
│   ├── test_tsmix.py
│   └── test_dgan_shapes.py
└── data/                                # gitignored — generated outputs
    ├── timesfm/*.arrow
    ├── forecastpfn/*.arrow
    ├── chronos_tsi/*.arrow
    ├── chronos_tcm/*.arrow
    ├── tsmix/*.arrow
    ├── dgan/
    │   ├── models/<dataset>.pt          # one checkpoint per GIFT-Eval test dataset
    │   └── samples/<dataset>.arrow
    └── gifteval_raw/                    # huggingface-cli download target (not committed)
```

## Dependencies (pyproject / requirements)

```
numpy>=1.26
scipy>=1.11          # only for scipy.stats.beta (ForecastPFN)
pandas>=2.0          # ForecastPFN + DGAN dataframe API
torch>=2.0           # DGAN
datasets>=2.16       # GIFT-Eval load_from_disk
gluonts[pro]         # GIFT-Eval + Arrow writer (same as Chronos)
pyyaml               # configs
tqdm
joblib               # parallel generation (KernelSynth template uses it)
```

No `tensorflow` anywhere (we strip the ForecastPFN TF import).
No `gretel_synthetics` package (we vendor only the `timeseries_dgan` subpackage +
shim `errors`).

## Implementation roadmap

### Phase 1 — Scaffolding (day 1)

1. Create `pyproject.toml`, virtualenv, install deps.
2. Stub `src/tsds/` package tree with `__init__.py` files.
3. Port `src/tsds/common/arrow_writer.py` — a 30-line wrapper around
   `gluonts.dataset.arrow.ArrowWriter` that accepts a batch of `(start,
   target, freq, item_id)` dicts. Use `sources/chronos2/code_kernelsynth/kernel-synth.py`
   as the structural template.
4. Port `src/tsds/common/freq.py` — enum of canonical frequencies with
   seconds-per-step and pandas offset aliases.

### Phase 2 — Generators with public code (days 2–3)

These can be "vendored + wrapped" without touching algorithm logic.

5. **ForecastPFN**: copy `sources/forecastpfn/code/*.py` into
   `src/tsds/forecastpfn_synth/`. Delete the `import tensorflow as tf` line
   and `TF_SCHEMA` dict from `constants.py`. Add `scripts/generate_forecastpfn.py`
   that loops `generate()` N times across the 6 frequency configs
   (minute/hourly/daily/weekly/monthly/yearly) and writes Arrow.

6. **DGAN vendor**: copy `sources/doppelganger/code/timeseries_dgan/` into
   `src/tsds/dgan/timeseries_dgan/`. Create `src/tsds/dgan/errors.py`:
   ```python
   class DataError(Exception): pass
   class InternalError(Exception): pass
   class ParameterError(Exception): pass
   ```
   Grep `dgan.py` for `from gretel_synthetics.errors import …` and rewrite to
   `from ..errors import …`.

7. **TSMix**: drop `sources/tsmix/code/tsmix_reference.py` into
   `src/tsds/tsmix/generator.py`. Add `scripts/generate_tsmix.py` that reads a
   corpus of Arrow files, runs TSMix Algorithm 1 for 10M augmentations, writes
   Arrow. Corpus = whatever the user points at (existing KernelSynth +
   GIFT-Eval pretrain).

### Phase 3 — Generators from paper (days 3–5)

All three are `<300 lines` of numpy. Use the pseudocode stubs in the notes.

8. **TimesFM prior**: lift `sample_sine_series()` from
   `sources/timesfm/notes.md` into `src/tsds/timesfm_synth/generator.py`.
   Validate: generate 1k series at `ctx=512, horizon=128`, plot a dozen, eye-ball
   against Figure 3 of the TimesFM paper.

9. **Chronos-2 TSI**: lift `tsi()` stub from `sources/chronos2/notes.md`. Add
   Bahrpeyma 2021's 8-combination model (`sources/references/bahrpeyma_2021_methodsx_synth_ts.pdf`
   §2.3) to extend trend/seasonality primitives. Unit test: distribution of
   `periodogram_dominant_freq` across 10k generated series should be
   broad, not peaked.

10. **Chronos-2 TCM**: lift `tcm()` stub from `sources/chronos2/notes.md`. Use
    Runge 2023's temporal causal model formalism
    (`sources/references/runge_2023_causal_ts_review.pdf`) to pick a sensible
    DAG prior and structural-equation family. Add stability check (spectral
    radius < 0.95) and reject-resample. Validate: generated D-dim trajectories
    should not explode.

11. **Multivariatizers**: wrap a `base_gen` callable in
    `cotemporaneous_multivariatizer()` and `sequential_multivariatizer()` per
    the stubs. Makes TSI, TimesFM, and ForecastPFN multivariate when needed
    (Chronos-2 paper §4.2).

### Phase 4 — DoppelGANger per-dataset (days 5–8)

12. **GIFT-Eval adapter**: `src/tsds/gift_eval_adapter/load.py` — wrap
    `sources/gift-eval/code/data.py`. Exposes `iter_dataset_chunks(name,
    freq, T, stride) -> Iterator[(features, attributes)]`.
    - Attributes: per-chunk `[mean, std, skew, kurt]` of first half of the chunk
      (standard DGAN recipe for amplitude/shape conditioning).
    - Handles variable-length series via sliding windows.
    - Skips windows containing NaNs unless `mask_channel=True`, in which case it
      emits a second feature channel that is 1 where NaN, 0 otherwise.

13. **Feasibility filter**: use the table in `sources/gift-eval/notes.md §7` to
    drop dataset-frequency pairs that cannot produce >=1000 chunks even at
    stride=T/4. That table is authoritative — do not re-derive.

14. **Per-dataset training driver** `scripts/train_dgan_all.py`:
    - Loop over entries in `configs/dgan_per_dataset.yaml` (one per
      `<dataset_name>/<freq>` pair that passed feasibility).
    - Per entry: load chunks, create `DGAN(DGANConfig(max_sequence_len=T,
      sample_len=S, epochs=E, ...))`, call `train_numpy`, save to
      `data/dgan/models/<name>_<freq>.pt`.
    - Support `--only <name>` flag for incremental/restart training.
    - Total compute: ~1–2 GPU-days on one A100/4090 for ~24 feasible configs.

15. **Sampling** `scripts/generate_dgan.py`:
    - For each trained checkpoint, call `generate_numpy(n)`, write Arrow with
      `item_id=<dataset>_<freq>_<k>`, preserving GIFT-Eval's native freq code
      so downstream training knows the per-series frequency.

### Phase 5 — Validation + mixing (days 8–10)

16. **Diagnostic plots** `scripts/diagnostics.py`: for each generator output,
    emit:
    - 20 random traces (visual sanity).
    - Periodogram aggregate (should cover a wide frequency band).
    - Distribution of per-series mean / std / skew / kurt (heavy tails expected
      for ForecastPFN & TCM; near-Gaussian for TimesFM prior).
    - ACF/PACF lag-1..50 aggregate — flag any generator whose ACF is too flat or
      too uniform.

17. **Corpus mixing recipe** — suggested weights when blended with the user's
    existing stack (KernelSynth + Morpheus + GIFT-Eval pretrain):
    - Real: 40%
    - KernelSynth: 15%
    - Morpheus-HMM: 10%
    - TimesFM prior: 5%
    - ForecastPFN: 5%
    - Chronos TSI: 10%
    - Chronos TCM: 10% (if multivariate training)
    - TSMix (over the real+KernelSynth corpus): 5% (augmentation on top, not
      separate % slice)

    These are starting ratios, to be tuned by downstream GIFT-Eval skill score.

### Phase 6 — CI, tests, packaging (day 10+)

18. Unit tests per generator (shape + finite + no NaN).
19. Smoke test that writes Arrow and re-reads via `gluonts.dataset.arrow.ArrowReader`.
20. `pyproject.toml` entry points for each `generate_*` script.

## Offline-session checklist

Everything the offline session needs is in `sources/` — **no internet required
at implementation time**:

- [x] All generator source code (ForecastPFN, DGAN, TSMix reference, KernelSynth
      template) under `sources/*/code/`.
- [x] All papers as PDFs:
      `paper_timesfm.pdf`, `paper_forecastpfn.pdf`, `paper_chronos_v1.pdf`,
      `paper_chronos2.pdf`, `paper_gifteval.pdf`,
      `references/bahrpeyma_2021_methodsx_synth_ts.pdf`,
      `references/runge_2023_causal_ts_review.pdf`.
      (DoppelGANger paper not committed — too large; see
      [arxiv.org/abs/1909.13403](https://arxiv.org/abs/1909.13403).)
- [x] Blog posts as markdown (TimesFM ×2, Chronos ×3, DGAN ×1, GIFT-Eval ×1).
- [x] Per-method `notes.md` with algorithm summaries, commit hashes, numpy
      pseudocode for anything that needs reimplementation.
- [x] GIFT-Eval dataset list (`all_datasets.yaml`) and metadata (`dataset_properties.json`).

At implementation time the offline session only needs:
1. Python + the deps listed above (installable from a local wheel cache if the
   box has no PyPI access).
2. A GIFT-Eval data snapshot pre-downloaded to `./gifteval_raw/` via
   `huggingface-cli download Salesforce/GiftEval ... --local-dir ...` done
   from a connected machine.

## Known risks / open questions

- **TSI primitive list is a judgment call.** Bahrpeyma 2021 lists an 8-model
  composition grammar but no canonical primitive catalog. The notes commit to a
  conventional set — this is acceptable but likely differs from what the
  Chronos-2 team actually ran.
- **TCM graph prior is a judgment call.** Erdős–Rényi is simplest; Chronos-2
  may use something richer. Exposed as a config so we can swap in.
- **DGAN on single-series datasets** (`us_births/D`, `saugeenday/D`) only
  produces ~200–800 training chunks at T=64 stride=32. May be too few for
  stable GAN training; fall back to `epochs=50` and aggressive early stopping,
  or skip these.
- **Compute:** TSMix at 10M augmentations in parallel = few CPU-hours. TSI/TCM
  similar. DGAN = dominant cost at 1–2 GPU-days total.
- **Licensing:** ForecastPFN (Apache-2.0), gretel-synthetics (Apache-2.0),
  Chronos KernelSynth (Apache-2.0). All compatible; record attributions in
  `src/tsds/<pkg>/LICENSE` or top-of-file headers when vendoring.
