# ForecastPFN synthetic generator — source notes

## Provenance

- **Repo:** https://github.com/abacusai/ForecastPFN (Samuel Dooley, Gurnoor Singh Khurana, Chirag Mohapatra, Siddartha Naidu, Colin White — NeurIPS 2023)
- **Paper:** https://arxiv.org/abs/2311.01933 (local: `paper_forecastpfn.pdf`)
- **Pinned commit:** `919dda47b975c740a8d602537b339f2c4d05b8a9` (main, 2024-03-06)
- **Upstream directory:** `src/synthetic_generation/`

### Files pulled (all from the pinned commit)

| Local (`code/`) | Upstream path | Blob SHA | Size |
|---|---|---|---|
| `generate_series.py` | `src/synthetic_generation/generate_series.py` | `7f6b6f8a220d27f0b3b199906d207fb2bb8604c5` | 3.3 KB |
| `generate_series_components.py` | `src/synthetic_generation/generate_series_components.py` | `7bc88b240173868cdfac6273ad3770d9285a3e3f` | 5.2 KB |
| `series_config.py` | `src/synthetic_generation/series_config.py` | `09c0d06e956dae4bbff1c1b96f898c63dac9af33` | 0.9 KB |
| `config_variables.py` | `src/synthetic_generation/config_variables.py` | `9e8b280eda2206d1ce93939b3f03f1eb0d9bc4b4` | 0.9 KB |
| `constants.py` | `src/synthetic_generation/constants.py` | `505c9d75a1e1137e644f0d0a62fa82d149a53aba` | 0.9 KB |
| `utils.py` | `src/synthetic_generation/utils.py` | `1cf00b2e75e9c7c8a7d8f19bdb600bb7ec6958ab` | 2.0 KB |
| `config.example.yaml` | `src/synthetic_generation/config.example.yaml` | `cd3763923e35645275dc8c518ab4addd2721ad5a` | 0.4 KB |
| `main.py` | `src/synthetic_generation/main.py` | `df34c780ea4b0e8e4094910f76ab6ef5a0c9ae19` | 1.9 KB |

Skipped intentionally: `tf_generate_series.py` (TFRecord I/O wrapper), `visualize_data.ipynb` (2.8 MB notebook), everything in `src/` outside `synthetic_generation/` (model + training), `benchmark/`.

Note: `main.py` and `constants.py` import `tensorflow`/`tf_generate_series` — the *pure-generator* entry point is `generate_series.generate(...)`. You do not need TF to call that function; you only need TF if you drive `main.py` to write `.tfrecords`. `CONTEXT_LENGTH = 1000` is defined in `constants.py` (used by the transition coefficient and TF schema).

## Algorithm summary

A series is `series(t) = trend(t) * seasonal(t) * (1 + noise_term(t))` — multiplicative decomposition.

### Trend — `make_series_trend`
```
trend(t) = base + linear * (days - offset_lin)   # then
trend(t) *= exp ** (days - offset_exp)           # geometric factor
```
with `base = 1.0`, `linear ~ N(0, 0.01)`, `exp ~ N(1, 0.005 / timescale)`. `timescale` is days-per-step (D=1, W=7, MS=30, Y=12, H=1/24, min=1/1440), so sub-daily frequencies get much larger exponential drift per step.

### Seasonality — `make_series_seasonal` + `get_freq_component`
Product of per-cycle multiplicative factors `1 + amp_c * S_c(t)` where `S_c` is a sum of random sinusoidal harmonics at cycle `c`:
```
S_c(t) = Σ_{h=1..H} a_h sin(2π h · feat / N) + b_h cos(2π h · feat / N)
```
with `a_h, b_h ~ N(0, 1/h)` (smaller amplitudes at higher harmonics), then L2-normalized so Σ(a_h² + b_h²) = 1. Cycles used:

| Cycle | feat | H (harmonics) | N (period) |
|---|---|---|---|
| minute-in-hour | `dates.minute` | 10 | 60 |
| hour-of-day (`h`) | `dates.hour` | 10 | 24 |
| annual (`a`) | `dates.month` | 6 | 12 |
| month (`m`) | `dates.day` | 10 | 30.5 |
| week (`w`) | `dates.dayofweek` | 4 | 7 |

Per-cycle amplitudes are drawn frequency-dependently in `generate_series.__generate`:

| base freq | minute | h | w | m | a |
|---|---|---|---|---|---|
| min | U(0,1) | U(0,0.2) | — | — | — |
| H | U(0,0.2) | U(0,1) | — | — | — |
| D | — | — | U(0,1) | U(0,0.2) | — |
| W | — | — | — | U(0,0.3) | U(0,0.3) |
| MS | — | — | U(0,0.1) | — | U(0,0.5) |
| Y | — | — | U(0,0.2) | — | U(0,1) |

### Noise — `weibull_noise` (utils.py)
`weibull_noise(k, median, length)` returns `λ · np.random.weibull(k)` with `λ = median / log(2)^(1/k)` so that the sample median is exactly `median=1`. Then:
```
noise_term = 1 + scale * (weibull_noise - median)
```
- **Shape `k ~ U(1, 5)`** per series (heavy-tailed when k≈1, near-Gaussian when k≈3.4).
- **`scale`** sampled via `sample_scale()` with a 60-30-10 mixture:
  - 60%: `U(0, 0.1)` (low noise)
  - 30%: `U(0.2, 0.4)` (moderate)
  - 10%: `U(0.6, 0.8)` (high)
- `median=1` is fixed.

### "Augmentations" — what's actually in the code
The paper frames trend/seasonality/noise as the prior; the following are the additional stochasticities:

1. **Random start date** — `start ~ floor(BASE_START + (BASE_END-BASE_START) * Beta(5,1))`, i.e. biased toward recent dates (1885-01-01 to 2023-12-31 range).
2. **Linear offsets** (`ComponentScale offset`) — `linear, exp ~ U(-0.1, 0.5)`; `a, m, w ~ U(0, 1)` phase offsets.
3. **Phase transitions** (`Config.transition=True`) — generate two independent series `S1, S2` and blend with a logistic coefficient `f(t) = σ(k(t - m))` where `m = 0.5·L`, `a,b = 0.2·L, 0.8·L` and `k` set so `f(a)=0.1, f(b)=0.9`. This is ForecastPFN's equivalent of a "regime change" augmentation.
4. **Linear random walk injection** — `linear_random_walk_frac` in config: a fraction of series are replaced by a pure ±1 random walk (`get_random_walk_series`).
5. Not present in this repo: time warping or explicit spike injection as separately-named augmentations. Heavy-tailed spikes are *implicit* in the Weibull noise at low `k`. If you need warp/spike augmentations, add them downstream.

## Dependencies

Runtime (for the pure generator): `numpy`, `pandas`, `scipy` (only `scipy.stats.beta`). `constants.py` imports `tensorflow` at module load — for an offline port, replace the TF schema block with plain dict constants or guard the import.

## Minimal usage

```python
# adjust cwd so the flat imports in generate_series.py resolve
import sys; sys.path.insert(0, "sources/forecastpfn/code")

from config_variables import Config
Config.set_freq_variables(is_sub_day=False)     # use D / W / MS
Config.set_transition(False)

from generate_series import generate
cfg, df = generate(n=512, freq_index=0)         # 0=daily, 1=weekly, 2=monthly
# df has columns: series_values, noise; index = DatetimeIndex
x = df["series_values"].values
```

For a sub-daily run: `Config.set_freq_variables(True)` and `freq_index ∈ {0..5}` mapping to minute/hourly/daily/weekly/monthly/yearly.

To bypass the `tensorflow` import in `constants.py` for pure-numpy use, delete the `import tensorflow as tf` line and the `TF_SCHEMA` dict — `generate_series` only consumes `BASE_START`, `BASE_END`, `CONTEXT_LENGTH`.
