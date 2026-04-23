# DoppelGANger (DGAN) — source notes

## Paper

Lin et al., "Using GANs for Sharing Networked Time Series Data: Challenges,
Initial Promise, and Open Questions", IMC 2020.
arXiv: <https://arxiv.org/abs/1909.13403> · PDF: <https://arxiv.org/pdf/1909.13403>
(PDF not vendored here — 26 MB, fetch from arXiv when needed.)

## Why this source

Two candidate implementations exist:

- **(a) fjxmlzn/DoppelGANger** — original TensorFlow 1 code from the IMC 2020 paper authors. TF1 is end-of-life; requires Python <=3.7 and CUDA 10.x; very slow (reported 12.9 h on Wikipedia traffic).
- **(b) gretelai/gretel-synthetics** — clean PyTorch port by Gretel, inside the subpackage `src/gretel_synthetics/timeseries_dgan/`. ~40x faster on the same benchmark, Python 3.8+, torch 1.x–2.x, actively maintained, pickle-based `save`/`load`.

**Chosen: (b) Gretel PyTorch port.** Modern, flat API (`DGAN(config).train_numpy(...)`, `generate_numpy(n)`), handles attributes + multivariate features natively, supports per-example scaling for wide-range series, and has a Wasserstein-GP loss.

## Repo + commit

- Repo: `gretelai/gretel-synthetics`
- Default branch: `main`
- HEAD commit pinned at pull: **`d0d38665de7dc5bcb251b4fad905489d23309359`**
- Subpackage path: **`src/gretel_synthetics/timeseries_dgan/`**

## Files pulled

All placed flat at `sources/doppelganger/code/timeseries_dgan/`:

| File                  | Lines | Subtree SHA                                  | Purpose                                            |
|-----------------------|------:|----------------------------------------------|----------------------------------------------------|
| `__init__.py`         |     0 | `e69de29bb2d1d6434b8b29ae775ad8c2e48c5391`   | Empty package marker                               |
| `config.py`           |   152 | `e6b62fea270da86fb86e39844e0fd72f83bad6c2`   | `DGANConfig` dataclass + `OutputType`, `Normalization`, `DfStyle` enums |
| `dgan.py`             |  1915 | `e362356dab2ed0ebd95f4b0d72a2758aaddd4a51`   | `DGAN` class: train/generate API, dataframe converters, W-GP loss loop, save/load |
| `structures.py`       |    37 | `26b6c382aedc3c32b666ccecfd838cf8ef87aef2`   | `ProgressInfo` named tuple for progress callbacks  |
| `torch_modules.py`    |   408 | `5dad150d79cbfca540cc9da609831af2f54812f5`   | `Generator` (attribute MLP + feature LSTM) and `Discriminator` nets |
| `transformations.py`  |   866 | `b1488a05e735d58dbb3d5a378bbfdb58d33cfaac`   | One-hot / binary encoders, continuous scaling, example-level midpoint/halfrange, NaN helpers |

(`docs/`, `examples/timeseries_dgan.ipynb`, and `tests/timeseries_dgan/` were intentionally NOT pulled — we keep `sources/` minimal.)

Internal imports in `dgan.py` reference `gretel_synthetics.errors` for `DataError`, `InternalError`, `ParameterError`. When vendored offline, these need a shim (three trivial `Exception` subclasses) or we can rewrite imports to `pass`-through generic exceptions.

## Training & generation API

```python
from gretel_synthetics.timeseries_dgan.dgan import DGAN
from gretel_synthetics.timeseries_dgan.config import DGANConfig, OutputType

config = DGANConfig(
    max_sequence_len=T,         # required; must be divisible by sample_len
    sample_len=S,                # steps emitted per LSTM cell
    batch_size=1024,
    epochs=400,                  # default; can drop to ~50-100 for small datasets
    cuda=True,
)

model = DGAN(config)

# features:   (N, T, F) float32 ndarray (or list[ndarray] for ragged)
# attributes: (N, A) ndarray, optional
model.train_numpy(
    features=features,
    attributes=attributes,
    feature_types=[OutputType.CONTINUOUS] * F,
    attribute_types=[OutputType.DISCRETE] * A,  # or CONTINUOUS
)

syn_attrs, syn_feats = model.generate_numpy(n=10_000)

model.save("dgan.pt")
model_2 = DGAN.load("dgan.pt")
```

`train_dataframe` and `generate_dataframe` provide "wide" (one row per example) and "long" (one row per time-step, grouped by `example_id_column`) formats — useful if the GIFT-Eval datasets arrive as long-format CSVs.

## Data shape expectations

- **features**: `(N_examples, T=max_sequence_len, F=n_features)` — multivariate supported out of the box.
- **attributes**: `(N_examples, A)` — fixed per-example metadata (categorical or continuous). Optional; if omitted DGAN will still train feature-only.
- `max_sequence_len` is fixed across all examples in a single model. For variable-length GIFT-Eval series, chunk into overlapping or tiled windows of length `T`.
- `sample_len` must divide `max_sequence_len`. Typical: `T=20, S=5` or `T=96, S=8`. Paper uses `S=5-10`.
- NaNs are **not supported**; the module exposes `nan_linear_interpolation()` and `validation_check()` helpers.

## Key DGANConfig hyperparameters (defaults)

Model structure:
- `attribute_noise_dim=10`, `feature_noise_dim=10`
- `attribute_num_layers=3`, `attribute_num_units=100`
- `feature_num_layers=1`, `feature_num_units=100` (LSTM)
- `use_attribute_discriminator=True`
- Internal feature discriminator is fixed at `num_layers=5, num_units=200` (hard-coded in `dgan._build`).

Data transformation:
- `normalization=ZERO_ONE` (sigmoid output) — flip to `MINUSONE_ONE` (tanh) for zero-mean series.
- `apply_feature_scaling=True`, `apply_example_scaling=True` (critical for wide-range series; adds midpoint+halfrange as synthesized attributes).
- `binary_encoder_cutoff=150` (discrete columns with >150 unique values use binary encoding).

Loss:
- `gradient_penalty_coef=10.0`, `attribute_gradient_penalty_coef=10.0`, `attribute_loss_coef=1.0`.

Training:
- `generator_lr = discriminator_lr = attribute_discriminator_lr = 0.001`
- `beta1=0.5` across all three Adam optimizers.
- `batch_size=1024`, `epochs=400`, `discriminator_rounds=1`, `generator_rounds=1`.
- `cuda=True`, `mixed_precision_training=False`.

Blog's empirical tweak: `batch_size=1000` and lr `1e-4` gave more consistent convergence on Wikipedia traffic.

## Dependencies

- `torch` (any 1.x or 2.x)
- `numpy`
- `pandas` (only needed for the dataframe API; skip-able if we use `train_numpy` exclusively)
- Internal: `gretel_synthetics.errors` — vendor a 5-line shim defining `DataError`, `InternalError`, `ParameterError` as `Exception` subclasses.

No scikit-learn, no TF, no Gretel cloud deps in this subpackage.

## Plan for per-dataset use on GIFT-Eval

For each test dataset `d` in GIFT-Eval:

1. **Load** the raw series as (N_series, variable T_i, channels).
2. **Chunk** each series into non-overlapping windows of length `T = max_sequence_len`. Choose `T` from the dataset's dominant seasonality × a small multiple — e.g., hourly data → `T=168` (weekly), daily → `T=30` or `T=56`, etc. Ensure `T % sample_len == 0` (pick `sample_len ∈ {4, 7, 8, 12, 24}` accordingly).
3. **Build attributes** per chunk:
   - `dataset_id` one-hot (only one value if one model per dataset, but still useful for mixed training).
   - `frequency_code` one-hot over GIFT-Eval's canonical frequency set (H, D, W, M, Q, A, etc.).
   - `series_id_bucket` or series-hash discrete (helps model distinguish between series within a dataset).
   - Optional continuous: chunk start-day-of-year normalized, or chunk index within parent series.
4. **Fit**: one `DGAN` per dataset with `epochs=100-400` depending on N.
5. **Generate**: for each original series, sample enough `(attrs, feats)` pairs to cover its length, then **de-normalize + stitch** chunks back. Per-example scaling is already undone internally — we just concatenate feature windows in time order.
6. **Save** `.pt` checkpoint per dataset.

The user said "one DGAN per dataset," which avoids cross-dataset attribute alignment headaches.

## Multivariate support

**Yes.** Features are shape `(N, T, F)` with any `F >= 1`; each feature channel gets its own output head with either sigmoid/tanh (continuous) or softmax (discrete). Attribute vector can mix discrete and continuous dimensions freely. This is the native design space of the paper.

## Compute footprint estimate

From the blog's Wikipedia benchmark (50k examples, T=550, single feature, one NVIDIA GPU, batch 1000, 400 epochs → 0.3 h = **~18 min**):

- Per-epoch time scales linearly with `N × T × F` and with LSTM hidden size.
- GIFT-Eval per-dataset size: typically 10³–10⁵ chunks after windowing.
- **GPU**: **0.2–2 GPU-hours per dataset** at defaults; GIFT-Eval has ~24 test datasets → **~1–2 GPU-days total** on one modern GPU (A100 / 4090 / M-series equivalent). Very tractable.
- **CPU-only**: 10–40× slower → ~40–80 CPU-days total. Feasible for smallest datasets only; GPU strongly recommended.
- Peak GPU memory at defaults: ~2–4 GB; bump `batch_size` to 2048 on a 24 GB card for more speed, or enable `mixed_precision_training=True`.

## Known blockers / caveats

1. `gretel_synthetics.errors` import — trivially vendorable (3 classes).
2. `max_sequence_len` is fixed per model — GIFT-Eval variable-length handling requires our chunk+stitch pipeline; native "long" auto-split in `train_dataframe` just tiles with no overlap, which is fine but drops remainders.
3. No built-in conditioning on calendar/exogenous covariates beyond fixed attributes — time-varying covariates (e.g., holidays) would have to be passed as additional feature channels, which DGAN will try to learn to generate (not always desired).
4. DGAN is not probabilistic in the forecasting sense — it generates full sequences, not conditional futures. For GIFT-Eval *evaluation* we likely treat synthetic series as an augmentation / statistics-matching exercise rather than a forecaster.
5. `epochs=400` default is aggressive for small datasets; start with 50–100 and scale up if attribute/feature distributions miss.
6. The internal feature discriminator's `num_layers=5, num_units=200` is hard-coded — changing it requires editing `dgan._build`.
