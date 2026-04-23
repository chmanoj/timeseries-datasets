# GIFT-Eval Test Split - Notes for Per-Dataset DoppelGANger Training

Source material gathered 2026-04-23.

## 1. Canonical dataset list

GIFT-Eval exposes **28 base datasets** (some with multiple sampling frequencies,
yielding 55 short-term configurations and 98 total configs across short/medium/long
terms for evaluation).

The authoritative enumeration of the 55 short-term configs lives in a **single
file** in the repo:

```
cli/conf/analysis/datasets/all_datasets.yaml
```

Each entry is a Hydra-instantiated `gift_eval.data.Dataset(name=..., term="short", to_univariate=...)`.
The `to_univariate=True` flag is applied to datasets that are natively
multivariate but evaluated one channel at a time.

Per-dataset domain/freq/num_variates metadata lives in
`notebooks/dataset_properties.json` (also saved locally).

## 2. The 28 base datasets

| # | Base name | Domain | Freq code(s) in test split | Native # variates | Note |
|---|-----------|--------|-----------------------------|-------------------|------|
| 1  | m4_yearly                    | Econ/Fin    | A                 | 1  | univariate |
| 2  | m4_quarterly                 | Econ/Fin    | Q                 | 1  | univariate |
| 3  | m4_monthly                   | Econ/Fin    | M                 | 1  | univariate |
| 4  | m4_weekly                    | Econ/Fin    | W                 | 1  | univariate |
| 5  | m4_daily                     | Econ/Fin    | D                 | 1  | univariate |
| 6  | m4_hourly                    | Econ/Fin    | H                 | 1  | univariate |
| 7  | electricity                  | Energy      | 15T, H, D, W      | 1  | univariate (per-meter) |
| 8  | solar                        | Energy      | 10T, H, D, W      | 1  | univariate (per-plant) |
| 9  | ett1                         | Energy      | 15T, H, D, W      | 7  | multivariate -> to_univariate |
| 10 | ett2                         | Energy      | 15T, H, D, W      | 7  | multivariate -> to_univariate |
| 11 | hospital                     | Healthcare  | M                 | 1  | univariate |
| 12 | covid_deaths                 | Healthcare  | D                 | 1  | univariate |
| 13 | us_births                    | Healthcare  | D, W, M           | 1  | univariate |
| 14 | saugeenday (river flow)      | Nature      | D, W, M           | 1  | univariate |
| 15 | temperature_rain_with_missing| Nature      | D                 | 1  | univariate, has NaNs |
| 16 | kdd_cup_2018_with_missing    | Nature      | H, D              | 1  | univariate, has NaNs |
| 17 | jena_weather                 | Nature      | 10T, H, D         | 21 | multivariate -> to_univariate |
| 18 | car_parts_with_missing       | Sales       | M                 | 1  | univariate, has NaNs |
| 19 | restaurant                   | Sales       | D                 | 1  | univariate |
| 20 | hierarchical_sales           | Sales       | D, W              | 1  | univariate |
| 21 | LOOP_SEATTLE                 | Transport   | 5T, H, D          | 1  | univariate |
| 22 | SZ_TAXI                      | Transport   | 15T, H            | 1  | univariate |
| 23 | M_DENSE                      | Transport   | H, D              | 1  | univariate |
| 24 | bitbrains_fast_storage       | Web/CloudOps| 5T, H             | 2  | multivariate -> to_univariate |
| 25 | bitbrains_rnd                | Web/CloudOps| 5T, H             | 2  | multivariate -> to_univariate |
| 26 | bizitobs_application         | Web/CloudOps| 10S               | 2  | multivariate -> to_univariate |
| 27 | bizitobs_service             | Web/CloudOps| 10S               | 2  | multivariate -> to_univariate |
| 28 | bizitobs_l2c                 | Web/CloudOps| 5T, H             | 7  | multivariate -> to_univariate |

Legend for freq codes: `A`=yearly, `Q`=quarterly, `M`=monthly, `W`=weekly,
`D`=daily, `H`=hourly, `15T`/`10T`/`5T`=15/10/5 minutes, `10S`=10 seconds.

Multi-freq datasets: the same raw series are resampled by the benchmark authors
to produce multiple "dataset configs" (e.g. `electricity/15T`, `electricity/H`).
This gives 55 short-term configurations from these 28 bases.

## 3. HuggingFace source

- Train/test pool: `Salesforce/GiftEval` (https://huggingface.co/datasets/Salesforce/GiftEval)
- Pretraining pool (not relevant for test split work): `Salesforce/GiftEvalPretrain`
- Leaderboard: `Salesforce/GIFT-Eval`

Both are **public / ungated** as of this writing (no `gated: true` flag and no
access-request gate mentioned anywhere in the repo). Standard HF auth via
`huggingface-cli login` is all that is needed.

## 4. Loading datasets programmatically

The repo's loader `src/gift_eval/data.py` expects the data to be pre-downloaded
to local disk via `huggingface-cli download` and then read with
`datasets.load_from_disk`. Canonical flow:

```bash
# one-time download (single tarball-style HF dataset that contains all 28)
huggingface-cli download Salesforce/GiftEval \
    --repo-type=dataset \
    --local-dir ./gifteval_data

echo "GIFT_EVAL=$(pwd)/gifteval_data" >> .env
```

```python
from gift_eval.data import Dataset

# Short-term, keep multivariate shape where applicable
ds = Dataset(name="electricity/H", term="short", to_univariate=False)

# gluonts iterators for the three splits
train_it = ds.training_dataset     # TrainingDataset
val_it   = ds.validation_dataset
test_it  = ds.test_data            # gluonts TestData (generator of (input, label) windows)

print(ds.freq, ds.prediction_length, ds.target_dim, ds.windows)
```

Under the hood `load_from_disk(storage_path / name)` means each sub-folder of the
HF dataset (e.g. `electricity/H`) is an independent arrow dataset. For raw
access without going through gluonts you can just:

```python
import datasets
hf = datasets.load_from_disk("./gifteval_data/electricity/H").with_format("numpy")
# hf[i] has keys: "start", "target", "freq", "item_id" (and optionally "past_feat_dynamic_real")
# target shape: (T,) if univariate else (C, T)
```

## 5. Univariate vs multivariate (native shape)

Natively multivariate (`to_univariate=True` in YAML - the benchmark flattens
channels to separate series for eval, but for DGAN we may want to keep the full
vector):

- `ett1`, `ett2`                  : 7 channels
- `jena_weather`                  : 21 channels
- `bitbrains_fast_storage`        : 2 channels (CPU / mem / disk metrics pair)
- `bitbrains_rnd`                 : 2 channels
- `bizitobs_application`          : 2 channels
- `bizitobs_service`              : 2 channels
- `bizitobs_l2c`                  : 7 channels

Natively univariate but composed of **many independent series per dataset**
(ideal for DGAN, since DGAN trains on a population of fixed-length chunks):

- `electricity` (~370 series), `solar` (~137 series), `LOOP_SEATTLE` (323),
  `M_DENSE`, `SZ_TAXI`, `hospital` (767), `covid_deaths` (266),
  `car_parts` (2674), `restaurant`, `hierarchical_sales` (118),
  `temperature_rain` (422), `kdd_cup_2018` (270), `us_births`, `saugeenday`.

Monolithic single-series datasets (only one or a few long series):

- `saugeenday` is a single multi-decade series -> downsampled to weekly/monthly
  gives only one series. Same for `us_births`.
- `m4_*` are many independent series (484k aggregate; a few thousand per subset).

## 6. Series-length variability - implications for DGAN chunking

The loader's `_min_series_length` and `windows` properties reveal that series
lengths vary widely within many datasets, driving the test-window count down to
1 in some cases and up to 20 (MAX_WINDOW) in others.

Rough length buckets (from the paper + loader logic):

| Dataset family                 | Typical series length (per-freq) | Min-length risk |
|--------------------------------|----------------------------------|-----------------|
| m4_hourly / m4_daily / m4_weekly| 700 - 900                       | low  |
| m4_monthly / m4_quarterly       | 24 - 470                        | some yearly series under 30 points |
| electricity (15T)              | ~26k                             | very low |
| electricity (D / W)            | ~1k / 150                        | medium (weekly aggr) |
| solar (10T)                    | ~52k                             | very low |
| ett1 / ett2 (15T)              | ~69k                             | very low |
| jena_weather (10T)             | ~52k                             | very low |
| LOOP_SEATTLE (5T)              | ~105k                            | very low |
| SZ_TAXI (15T)                  | ~2976                            | low |
| bizitobs_l2c (5T)              | ~25k                             | very low |
| bizitobs_application (10S)     | ~8640                            | low |
| bitbrains_* (5T)               | 100 - 8640 (very heterogeneous)  | high - series are VM traces of variable life |
| car_parts_with_missing (M)     | ~51                              | high - too short for many chunks |
| hospital (M)                   | 84                               | medium |
| covid_deaths (D)               | 212                              | medium |
| us_births (D)                  | 7305 (single series)             | but only 1 series - bad for DGAN |
| saugeenday (D)                 | 23741 (single series)            | but only 1 series - bad for DGAN |
| temperature_rain (D)           | 725                              | low |
| kdd_cup_2018 (H)               | ~10k (per station)               | low |
| hierarchical_sales (D)         | 1825                             | low |
| restaurant (D)                 | ~500                             | medium |

For DGAN this matters because DGAN needs a **population of i.i.d. fixed-length
sequences**. Data-engineering choices:

- Use a sliding window across each long series to generate DGAN samples;
  window = `T` (see plan below), stride = `T // 2` or `T // 4`.
- Drop series shorter than `T` outright or pad with a mask feature.
- For single-series datasets (saugeenday, us_births), DGAN training is only
  feasible by chunking the one long series into many windows - treat each
  window as an "entity" with no true attribute variation.

## 7. DGAN training plan (per-dataset)

DoppelGANger expects: `(attributes[B, A], features[B, T, F])` with `T` fixed per
training run, `A` = attribute dim, `F` = number of feature channels.

### Chunk size T (recommended starting points)

Heuristic: `T = max(2 * prediction_length, seasonality_lookback)`. Using the
loader's `PRED_LENGTH_MAP`:

- Secondly (`10S`): pred_len=60 -> T=128 or 256
- Minutely (`5T`,`10T`,`15T`): pred_len=48 -> T=96 or 128
- Hourly: pred_len=48 -> T=168 (one week) or 336
- Daily: pred_len=30 -> T=64 or 128 (capture weekly+monthly seasonality)
- Weekly: pred_len=8 -> T=32 or 64
- Monthly: pred_len=12 -> T=36 or 48 (3-4 years)
- Quarterly/Yearly: pred_len=8/6 -> T=16 or 24 (but often series too short)

### Attribute vector design

Minimal viable attribute vector per sample:

- `freq_code`   : one-hot over the 10 frequencies {10S, 5T, 10T, 15T, H, D, W, M, Q, A}
- `domain`      : one-hot over the 7 domains {Econ/Fin, Energy, Healthcare, Nature, Sales, Transport, Web/CloudOps}
- `dataset_id`  : one-hot over 28 (optional - only if training ONE global DGAN)
- `series_id_hash`: continuous low-dim embedding or dropped
- Per-series statistics (mean, std, skew, kurt of the *first half* of the
  series) - DGAN conditions generation on these so synthetic samples preserve
  the amplitude regime.

For **per-dataset** DGAN training (the user's stated plan), drop `dataset_id`
and possibly `domain`/`freq` since they are constant; keep the per-series
statistics as the attribute vector. That is the standard DGAN recipe.

### Feasibility thresholds (min series counts for DGAN per dataset)

DGAN rule of thumb: needs at least **~1000 training samples** (windows). With
sliding windows of length T and stride `T/2`:

| Dataset                | # series | Typical length | Windows at T=128, stride=64 | DGAN feasible? |
|------------------------|----------|----------------|------------------------------|----------------|
| electricity/H          | 370      | 26k            | ~151k                        | yes, very comfortable |
| solar/H                | 137      | 52k            | ~111k                        | yes |
| ett1/H, ett2/H         | 1        | 69k            | ~1075                        | yes (single series, chunked) |
| jena_weather/H         | 1        | 52k            | ~815                         | borderline; use stride=32 -> ~1630 |
| LOOP_SEATTLE/H         | 323      | 8.7k           | ~44k                         | yes |
| SZ_TAXI/H              | 156      | 2976           | ~7.2k                        | yes |
| M_DENSE/H              | 30       | 17.5k          | ~8.2k                        | yes |
| bitbrains_*/H          | 500-1250 | heterogeneous  | ~5-20k                       | yes (after filtering short VMs) |
| bizitobs_application   | 1        | 8640           | ~134                         | marginal; reduce T=64 -> ~270 |
| bizitobs_service       | 1        | 8640           | ~134                         | marginal |
| bizitobs_l2c/H         | 1        | 4032           | ~62                          | infeasible - drop or reduce T |
| m4_hourly              | 414      | 700            | ~4.7k                        | yes |
| m4_daily               | 4227     | 93-9919        | ~4k+                         | yes |
| m4_monthly             | 48000    | 42-2794        | many                         | yes |
| m4_quarterly           | 24000    | 16-866         | some series too short        | yes after filter |
| m4_yearly              | 23000    | 13-835         | most series shorter than T=16| marginal; T must be small |
| hospital (M)           | 767      | 84             | 0 at T=48 stride=24          | infeasible at monthly |
| covid_deaths (D)       | 266      | 212            | ~2.4k at T=64 stride=32      | yes |
| us_births/D            | 1        | 7305           | ~228 at T=64 stride=32       | marginal |
| saugeenday/D           | 1        | 23741          | ~742 at T=64 stride=32       | marginal; stride=16 -> ~2966 |
| temperature_rain/D     | 422      | 725            | ~8.7k                        | yes |
| kdd_cup_2018/H         | 270      | 10.9k          | ~46k                         | yes |
| car_parts/M            | 2674     | 51             | 0 at T=48                    | infeasible at monthly |
| restaurant/D           | 807      | 501            | ~11k                         | yes |
| hierarchical_sales/D   | 118      | 1825           | ~3.2k                        | yes |

**Rule summary:**

- Yearly / quarterly / monthly aggregations of datasets with short records
  (`car_parts/M`, `hospital/M`, `m4_yearly`, `us_births/M`, `saugeenday/M`,
  `hierarchical_sales/W` at T=32) are **infeasible for DGAN** or need
  aggressive stride reduction.
- Everything at hourly or sub-hourly frequency is comfortably feasible for
  per-dataset DGAN.
- Single-series datasets (`saugeen*`, `us_births`, `ett1`, `ett2`,
  `jena_weather`, `bizitobs_*`) need the chunking-as-population trick;
  attribute vector should be the per-chunk first-half statistics so the
  generator has something to condition on.
- Datasets with `_with_missing` (NaNs present in targets) need a pre-pass
  to either impute or to emit a NaN-mask feature channel inside DGAN's
  `features` tensor.

### Starting per-dataset recipe

```python
recipe = {
    "freq":        "...",   # from ds.freq
    "T":           128,     # see table above
    "stride":      64,
    "attr_dim":    k,       # k per-chunk statistics (mean, std, skew, kurt, ...)
    "feat_dim":    ds.target_dim,   # 1 for univariate, C for multivariate
    "min_samples": 1000,
    "mask_channel": True if "with_missing" in name else False,
}
```

## 8. Files saved locally

- `code/README.md`                  - repo README with HF path and loader usage
- `code/all_datasets.yaml`          - authoritative list of 55 short-term configs
- `code/sample.yaml`                - small subset (for testing analysis pipeline)
- `code/data.py`                    - the `Dataset` loader (gluonts interface, `_min_series_length`, `windows`, `prediction_length`)
- `code/analyzer.py`                - feature-analysis utility (referenced by `cli.analysis`)
- `code/dataset_properties.json`    - per-base-dataset `{domain, frequency, num_variates}` metadata
- `paper_gifteval.pdf`              - arXiv 2410.10393
- `blog_salesforce.md`              - Salesforce blog post as markdown
