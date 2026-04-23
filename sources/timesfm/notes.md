# TimesFM Synthetic Data Generator — Source Notes

## Upstream status

**NOT PUBLIC — must reimplement from paper.**

The public TimesFM repository ([google-research/timesfm](https://github.com/google-research/timesfm), master commit
`d720daa6786539c2566a44464fbda1019c0a82c0`, tag `v1.2.6`) ships inference and
fine-tuning code only. The entire repo tree (134 files) was scanned; there is
no `synth*.py`, `sine*.py`, `data_gen*.py`, or `prior*.py`. The only data
loader in the repo is a CSV/pandas loader at `v1/src/timesfm/data_loader.py`,
which is unrelated to synthetic generation. The pretraining stack (Pax/JAX
training loop, TFDS pipelines, Google-internal real-world corpus) was never
open-sourced. Blog and paper confirm synthetic data was used at pretraining
time only — the model weights on HuggingFace are the only artifact.

Therefore: reimplement the sine/cosine prior directly from paper
[arXiv:2310.10688](https://arxiv.org/abs/2310.10688) Section 3.4 and
Appendix A.1 ("Synthetic Data Generation").

Reference implementations of the same family of priors to cross-check against:
- ForecastPFN ([abacusai/ForecastPFN](https://github.com/abacusai/ForecastPFN),
  `src/series_generation.py`) — related but different parameterization
  (trend + seasonality + noise model).
- Chronos synthetic ("KernelSynth"): Gaussian Process kernel bank, also
  different (not what TimesFM uses).
- Lag-Llama synthetic: uses ARMA + trend mixtures, also different.

None of the above is a drop-in match for TimesFM's sine-mixture prior;
the closest conceptual ancestor is the "meta-learning over sinusoids"
setup from Finn et al. MAML (2017) and Garnelo et al. NP / CNP papers.

## Algorithm (paraphrased from paper §3.4 / appendix)

Each synthetic series of length `L = ctx_len + horizon_len` is the sum of
`K` sinusoidal components, each with random period, phase, amplitude, plus
piecewise "activation gates" that turn components on/off over sub-intervals
(mimics regime switches / trends in real data), plus additive Gaussian noise.

```
for each synthetic sample:
    L = context_len + horizon_len                       # e.g. 512 + 128 = 640
    K ~ Uniform{1, ..., Kmax}                           # number of components
    weights w_k ~ Uniform(0, 1), then normalize so sum w_k = 1
    x(t) = 0
    for k in 1..K:
        period p_k   ~ Uniform(4, L/2)                  # periods in timesteps
        phase  phi_k ~ Uniform(0, 2*pi)
        fn_k         ~ {sin, cos}                        # pick one
        delay  d_k   ~ Uniform(0, L)                    # random start offset
        # activation gate: a random binary mask over [0, L)
        # paper describes it as piecewise-constant "on/off" intervals sampled
        # with ~1-3 change-points, so each component is active only on some
        # contiguous sub-range(s) of the series
        gate_k(t)    ~ RandomPiecewiseBinary(L, num_changepoints ~ U{0,3})
        comp_k(t)    = fn_k(2*pi*(t - d_k)/p_k + phi_k)
        x(t) += w_k * gate_k(t) * comp_k(t)

    # optional linear trend added on top
    slope     ~ Normal(0, sigma_trend)
    intercept ~ Normal(0, sigma_intercept)
    x(t) += slope * (t/L) + intercept

    # noise
    epsilon(t) ~ Normal(0, sigma_noise)
    x(t) += epsilon(t)

    # optional per-series global scale / sign flip
    x = x * RandomSign() * RandomLogNormalScale()
```

## Hyperparameters (from paper + defaults we'll use)

| Knob                | Value / range                           |
|---------------------|-----------------------------------------|
| `ctx_len`           | 512 (TimesFM 1.0) / 2048 (2.0) / 16k (2.5); pick one per run |
| `horizon_len`       | 128                                     |
| `L = ctx + horizon` | 640 / 2176 / ...                        |
| Number of components `K` | Uniform integer in `{1, ..., 5}` (paper says "a few") |
| Period `p_k`        | Uniform in `[4, L/2]`                   |
| Phase `phi_k`       | Uniform in `[0, 2*pi]`                  |
| Delay `d_k`         | Uniform in `[0, L]`                     |
| Activation gate     | Piecewise-constant binary, 0–3 change-points |
| Weights `w_k`       | Uniform(0,1), L1-normalized             |
| Trend slope         | Normal(0, 0.1) or disabled              |
| Noise `sigma_noise` | 0.1 * series_std (or fixed 0.1)         |
| Global scale        | LogNormal(0, 1) with prob 0.5, else 1   |
| Total synthetic points (paper) | ~300B of the 300B token corpus; they generate on-the-fly, not stored |

## Minimal numpy sketch (drop-in starting point)

```python
import numpy as np

def _piecewise_binary(L: int, max_changepoints: int = 3, rng=None):
    rng = rng or np.random.default_rng()
    n_cp = rng.integers(0, max_changepoints + 1)
    if n_cp == 0:
        # always on, or always off with 50/50
        return np.ones(L, dtype=np.float32) if rng.random() < 0.5 else np.ones(L, dtype=np.float32)
    cps = np.sort(rng.integers(1, L, size=n_cp))
    mask = np.zeros(L, dtype=np.float32)
    state = rng.integers(0, 2)
    prev = 0
    for cp in cps:
        mask[prev:cp] = state
        state = 1 - state
        prev = cp
    mask[prev:] = state
    return mask


def sample_sine_series(
    ctx_len: int = 512,
    horizon_len: int = 128,
    k_max: int = 5,
    sigma_noise: float = 0.1,
    add_trend: bool = True,
    rng=None,
) -> np.ndarray:
    rng = rng or np.random.default_rng()
    L = ctx_len + horizon_len
    t = np.arange(L, dtype=np.float32)

    K = int(rng.integers(1, k_max + 1))
    w = rng.uniform(0.0, 1.0, size=K).astype(np.float32)
    w /= w.sum()

    x = np.zeros(L, dtype=np.float32)
    for k in range(K):
        period = rng.uniform(4.0, L / 2.0)
        phase  = rng.uniform(0.0, 2.0 * np.pi)
        delay  = rng.uniform(0.0, L)
        fn     = np.sin if rng.random() < 0.5 else np.cos
        gate   = _piecewise_binary(L, rng=rng)
        comp   = fn(2.0 * np.pi * (t - delay) / period + phase)
        x += w[k] * gate * comp.astype(np.float32)

    if add_trend:
        slope     = rng.normal(0.0, 0.1)
        intercept = rng.normal(0.0, 0.1)
        x += (slope * (t / L) + intercept).astype(np.float32)

    x += rng.normal(0.0, sigma_noise, size=L).astype(np.float32)

    # global sign + log-normal scale
    if rng.random() < 0.5:
        x = x * float(rng.lognormal(0.0, 1.0))
    if rng.random() < 0.5:
        x = -x

    return x   # shape (L,)
```

Batched version (for training loader): wrap the above in a generator that
yields `(context, target)` pairs by slicing at index `ctx_len`.

## Dependencies

- `numpy` — only hard requirement for the generator itself.
- (Optional) `torch` / `jax` — only for collating into training batches
  on-device; the generator is pure-numpy.
- No `scipy` needed (no FFT, no KDE, no GP).

## Files in this folder

- `paper_timesfm.pdf` — full paper (arXiv 2310.10688)
- `blog_google_research.md` — Feb 2024 launch blog
- `blog_fewshot.md` — Sept 2025 TimesFM-ICF follow-up blog
- `code/` — **empty**; upstream does not publish the generator
- `notes.md` — this file
