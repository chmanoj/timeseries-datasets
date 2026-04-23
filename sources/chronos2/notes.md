# Chronos-2 synthetic generators — TSI and TCM — notes

## Public-code status: NOT released

Verified on 2026-04-23:

- **`amazon-science/chronos-forecasting`** (main,
  commit `32111085d85de6cc17d0ea4dd08adba324f57590`):
  the full `src/chronos/chronos2/` module is present
  (`config.py`, `dataset.py`, `layers.py`, `model.py`, `pipeline.py`,
  `trainer.py`, `__init__.py`) but contains **no synthetic data generator**.
  `dataset.py` only implements train/val/test batch iterators over existing
  arrow files; no TSI/TCM/multivariatizer code.
  - Grep for `tsi|tcm|synth|mixup|tsmixup|dirichlet|causal|dag` across all
    `src/chronos/chronos2/*.py` → no hits.
  - Full repo tree: only `scripts/kernel-synth.py` contains synth code.
  - Branches checked: `main`, `v2.0.x`, `chronosx`, `mlx`, `wavetoken`,
    `paper-release`. None contain TSI/TCM.

- **`autogluon/autogluon`** (master, via repo tree API):
  only file is `timeseries/src/autogluon/timeseries/models/chronos/chronos2.py`,
  which is a thin inference wrapper. Grep for
  `tsi|tcm|synth|mixup|dirichlet|causal|dag` → no hits.

- **HuggingFace** has `autogluon/chronos-2-synth` listed as a model card in
  the README, which is the checkpoint trained **only on synthetic data** —
  but the generator code itself is not released.

**Conclusion:** no public reference implementation of TSI or TCM. We must
reconstruct from the paper + its two citations. The paper's technical report
(arXiv:2510.15821, `paper_chronos2.pdf`) gives only a two-bullet description
(§4.1, p. 7) — there is no pseudocode and no primitive list in the paper.
The cited references are where the algorithmic detail lives:

- **TSI** — Bahrpeyma, Roantree, Cappellari, Scriney, McCarren,
  "A methodology for validating diversity in synthetic time series generation",
  *MethodsX* 8:101459 (2021).
- **TCM** — Runge, Gerhardus, Varando, Eyring, Camps-Valls,
  "Causal inference for time series", *Nature Reviews Earth & Environment* (2023).

Neither is loaded into this directory yet — the offline session will need to
pull those to get the concrete primitive lists and DAG sampling scheme. Below
is what the Chronos-2 paper itself commits to, plus reasonable defaults that
match the cited work.

## What the Chronos-2 paper says (§4.1, p. 7, verbatim paraphrase)

> "To further enhance data diversity, we generated synthetic data using two
> approaches:
>
> - **TSI (Trend, Seasonality, and Irregularity):** based on Bahrpeyma et al.
>   (2021), this generator produces diverse synthetic series by randomly
>   constructing and combining different trend, seasonality, and irregularity
>   components.
>
> - **TCM (Temporal Causal Model):** this generator samples random causal
>   graphs from a temporal causal model (Runge et al., 2023), from which time
>   series are generated via autoregression."

§4.2 then introduces **multivariatizers** that compose base univariate
generators (AR, ETS, TSI, KernelSynth) into multivariate series:

- **Cotemporaneous multivariatizers**: apply linear or nonlinear transformations
  at the same time step across base series → instantaneous correlations.
- **Sequential multivariatizers**: induce cross-time dependencies → lead–lag
  effects, cointegration.

The paper specifies **no hyperparameters** for TSI, TCM, or multivariatizers.
The ablation in §5.4 establishes that a Chronos-2 trained on synthetic data
only scores within ~1% skill-score of the main model on GIFT-Eval, i.e. this
synthetic pipeline is very strong — but no generator details are released.

## Reconstruction: TSI

Following Bahrpeyma et al. 2021 (the cited source), TSI additively composes
three families of primitives. Standard defaults for each family:

**Trend primitives** (choose one or a mixture):
- Constant: `T(t) = c`
- Linear: `T(t) = a + b * t`
- Polynomial (deg 2–3): `T(t) = sum_k a_k * t^k`
- Exponential: `T(t) = a * exp(b * t)` with small `|b|`
- Logarithmic: `T(t) = a + b * log(t + 1)`
- Piecewise-linear / change-point: join 2–4 linear segments at random break
  points

**Seasonality primitives** (sum 1–3 components):
- Sinusoid: `S(t) = A * sin(2*pi*t/P + phi)` with random amplitude `A`,
  period `P` drawn from a frequency bank, phase `phi ~ U[0, 2*pi]`
- Fourier: sum of K harmonics with decaying amplitudes
- Square / sawtooth / triangular wave for non-sinusoidal periodicity

**Irregularity primitives** (sum):
- Gaussian noise `eps(t) ~ N(0, sigma^2)`
- AR(1) / ARMA residuals for colored noise
- Occasional spikes / outliers (e.g. `~Bernoulli(p) * LogNormal`)
- Optional level shifts / ramps

**Composition:** additive
`x(t) = T(t) + S(t) * mask_season(t) + I(t)`,
with optional multiplicative variant `x(t) = T(t) * (1 + S(t)) + I(t)`.

**Output scaling:** post-generation standardization is typical; if feeding
into Chronos training the natural choice is mean-abs scaling to match TSMixup.

## Reconstruction: TCM

Following Runge et al. 2023 (temporal causal models in climate / causal
inference literature), TCM generates multivariate autoregressive data from a
**random time-lagged DAG**:

**DAG sampling:**
- Pick number of variables `D ~ U{d_min, d_max}` (e.g. 2–8).
- Sample contemporaneous graph: either **Erdős–Rényi** G(D, p_contemp) with
  small `p_contemp` (typical: 0.1–0.3), or sample a random topological order
  and drop each possible edge with probability `p_contemp`.
  Contemporaneous edges must form a DAG (use topological ordering).
- Sample lagged edges: for each ordered pair `(i, j)` and lag `ell ∈ {1,...,L_max}`
  (typical `L_max = 3–5`), include edge `X_i(t-ell) → X_j(t)` with
  probability `p_lag`.

**Structural equations per node:**
`X_j(t) = f_j(Pa_j(t)) + eps_j(t)`
where `Pa_j(t)` is the set of parents (contemporaneous + lagged). Common
choices:
- **Linear:** `f_j = sum_k w_{jk} * parent_k`, weights `w_{jk} ~ U[-1, 1] \ [-0.1, 0.1]`.
- **Nonlinear:** wrap linear combo with tanh, sigmoid, sign*sqrt(|.|), or soft-plus.
- Noise: `eps_j(t) ~ N(0, sigma_j^2)` or Student-t for heavy tails.

**Stability:** reject / rescale weights to keep the VAR spectral radius < 1 so
the series doesn't explode; burn-in of a few hundred steps before recording.

**Multivariate output:** length-T, D-dimensional trajectory. Rows are time,
columns are variables. Used directly as a multivariate training series, or
fed through a multivariatizer (cotemporaneous linear/nonlinear mix, or
sequential lagged mix) to further diversify.

## Hyperparameter defaults (best guess from paper + cited sources)

The Chronos-2 paper does not publish these. Reasonable defaults for an
offline implementation, to be tuned:

| knob | default |
|---|---|
| series length `T` | 1024 (matches KernelSynth) |
| TSI trend type | uniform over {const, linear, poly-2, poly-3, exp, log, piecewise} |
| TSI num seasonal harmonics | `U{0, 1, 2, 3}` |
| TSI seasonal period bank | {7, 12, 24, 30, 52, 168, 365, ...} scaled to `T` |
| TSI noise sigma | `U[0.01, 0.3]` * std(signal) |
| TCM D (num vars) | `U{2, 3, 4, 5, 6, 7, 8}` |
| TCM `p_contemp` | 0.2 |
| TCM `L_max` | 3 |
| TCM `p_lag` | 0.3 |
| TCM nonlinearity | `random.choice(['identity', 'tanh', 'sigmoid', 'softsign'])` |
| TCM noise sigma | `U[0.1, 0.5]` |

## Ambiguities / implementation-time judgment calls

1. **Primitive list for TSI is not published.** Bahrpeyma et al. 2021 proposes
   a *methodology for validating diversity*, not a canonical fixed primitive
   set. We must pick one; the list above is the conventional ForecastPFN /
   "trend+seasonality+noise" decomposition and is a reasonable start. Adding
   more primitives (e.g. chirps, dampened oscillations) is likely net-positive.
2. **TCM graph prior.** Erdős–Rényi vs preferential-attachment vs
   bounded-in-degree is not specified. ER is simplest and most common.
3. **Linear vs nonlinear structural equations mix.** Likely the Chronos-2 team
   samples a mix (some trajectories linear, some nonlinear) per batch; exact
   mix is unknown.
4. **Multivariatizer specifics.** Paper says "linear or nonlinear
   transformations at same time step" (cotemporaneous) and "dependencies
   across time" (sequential) but gives no parametric form. Natural choice for
   cotemporaneous: multiply base matrix `B ∈ R^{T x K}` (K base univariate
   series stacked as columns) by a random mixing matrix `M ∈ R^{K x D}` →
   `X = B @ M`, optionally wrap each column in a random nonlinearity.
   Sequential: autoregressive mix, `X[t] = A @ X[t-1] + base[t]` for random
   low-spectral-radius `A`.
5. **Covariate vs target role assignment.** Paper says "a subset of variates
   was randomly designated as known covariates" — the random mask needs a
   distribution (e.g. uniform over {0, 1, ..., D-1} covariates).
6. **TSI vs TCM ratio, and real:synthetic ratio for Chronos-2.** Not published;
   only the ablation shows synth-only is close to mixed.
7. **Output scaling / post-processing.** Paper is silent. Best match to the
   rest of the Chronos-2 pipeline: apply the same robust scaling the encoder
   expects, or leave raw and let the model's input normalizer handle it.

## Minimal pseudocode stubs (NumPy) for the offline session

These are *stubs* — they commit to specific defaults but are the right shape
for the offline session to flesh out.

```python
# TSI --------------------------------------------------------------------
import numpy as np

def tsi(T=1024, rng=None):
    rng = rng or np.random.default_rng()
    t = np.arange(T) / T

    # TREND
    trend_kind = rng.choice(['const', 'linear', 'poly', 'exp', 'log', 'piecewise'])
    if trend_kind == 'const':
        trend = np.full(T, rng.normal())
    elif trend_kind == 'linear':
        trend = rng.normal() + rng.normal() * t
    elif trend_kind == 'poly':
        d = rng.integers(2, 4)
        coeffs = rng.normal(size=d + 1)
        trend = sum(c * t**k for k, c in enumerate(coeffs))
    elif trend_kind == 'exp':
        trend = rng.normal() * np.exp(rng.uniform(-1, 1) * t)
    elif trend_kind == 'log':
        trend = rng.normal() + rng.normal() * np.log(1 + t * 10)
    else:  # piecewise linear
        n_seg = rng.integers(2, 5)
        bps = np.sort(rng.uniform(0, 1, size=n_seg - 1))
        trend = np.zeros(T)
        prev_b = 0.0
        val = rng.normal()
        for b in list(bps) + [1.0]:
            mask = (t >= prev_b) & (t < b)
            slope = rng.normal()
            trend[mask] = val + slope * (t[mask] - prev_b)
            val = trend[mask][-1] if mask.any() else val
            prev_b = b

    # SEASONALITY
    n_harm = int(rng.integers(0, 4))
    season = np.zeros(T)
    for _ in range(n_harm):
        period = rng.choice([7, 12, 24, 30, 52, 168, 365]) / T * T
        amp = rng.uniform(0.1, 2.0)
        phase = rng.uniform(0, 2 * np.pi)
        season += amp * np.sin(2 * np.pi * np.arange(T) / period + phase)

    # IRREGULARITY
    sigma = rng.uniform(0.01, 0.3) * (np.std(trend + season) + 1e-3)
    noise = sigma * rng.standard_normal(T)

    return trend + season + noise


# TCM --------------------------------------------------------------------
def tcm(T=1024, d_min=2, d_max=8, p_contemp=0.2, L_max=3, p_lag=0.3,
        nonlin=None, rng=None):
    rng = rng or np.random.default_rng()
    D = int(rng.integers(d_min, d_max + 1))

    # Contemporaneous DAG: random topological order, ER edges from earlier to later
    order = rng.permutation(D)
    A0 = np.zeros((D, D))
    for i_idx, i in enumerate(order):
        for j in order[i_idx + 1:]:
            if rng.uniform() < p_contemp:
                A0[j, i] = rng.uniform(-1, 1)  # edge i -> j

    # Lagged edges: A_ell[j, i] is weight from X_i(t-ell) to X_j(t)
    A_lag = np.zeros((L_max, D, D))
    for ell in range(1, L_max + 1):
        for i in range(D):
            for j in range(D):
                if rng.uniform() < p_lag:
                    A_lag[ell - 1, j, i] = rng.uniform(-0.5, 0.5)

    # Rescale lagged weights to keep spectral radius < 1 (stability)
    # Simple heuristic: scale so sum of max-abs row norms across lags < 0.95
    norm = sum(np.max(np.abs(A_lag[ell]).sum(axis=1)) for ell in range(L_max))
    if norm > 0.95:
        A_lag *= 0.95 / norm

    if nonlin is None:
        nonlin = rng.choice(['identity', 'tanh', 'softsign'])
    act = {'identity': lambda x: x,
           'tanh':     np.tanh,
           'softsign': lambda x: x / (1 + np.abs(x))}[nonlin]

    # Burn-in + simulate
    burn = 200
    X = np.zeros((T + burn, D))
    sigma = rng.uniform(0.1, 0.5, size=D)
    for t in range(L_max, T + burn):
        contemp = A0 @ X[t]                           # will be solved iteratively below
        lagged = sum(A_lag[ell - 1] @ X[t - ell] for ell in range(1, L_max + 1))
        eps = sigma * rng.standard_normal(D)
        # Solve (I - A0) X[t] = lagged + eps  (A0 is strictly lower triangular in `order`)
        X[t] = np.linalg.solve(np.eye(D) - A0, act(lagged + eps))

    return X[burn:]   # shape (T, D)
```

**Multivariatizer (cotemporaneous) stub:**

```python
def cotemporaneous_multivariatizer(base_gen, K=4, D=4, T=1024, rng=None):
    """base_gen() -> length-T 1-D array; returns (T, D) multivariate series."""
    rng = rng or np.random.default_rng()
    B = np.stack([base_gen() for _ in range(K)], axis=1)   # (T, K)
    M = rng.normal(size=(K, D))
    X = B @ M
    # random per-column nonlinearity
    for d in range(D):
        f = rng.choice(['identity', 'tanh', 'softsign'])
        if f == 'tanh': X[:, d] = np.tanh(X[:, d])
        elif f == 'softsign': X[:, d] = X[:, d] / (1 + np.abs(X[:, d]))
    return X
```

**Multivariatizer (sequential) stub:**

```python
def sequential_multivariatizer(base_gen, D=4, T=1024, rho=0.7, rng=None):
    rng = rng or np.random.default_rng()
    base = np.stack([base_gen() for _ in range(D)], axis=1)    # (T, D)
    A = rng.normal(scale=0.3, size=(D, D))
    # rescale spectral radius to rho
    eig = np.max(np.abs(np.linalg.eigvals(A)))
    if eig > 0: A *= rho / eig
    X = np.zeros_like(base)
    X[0] = base[0]
    for t in range(1, T):
        X[t] = A @ X[t - 1] + base[t]
    return X
```

## Files in this directory

- `paper_chronos_v1.pdf` — Chronos v1 (arXiv:2403.07815). Contains TSMix
  Algorithm 1 in Appendix A.
- `paper_chronos2.pdf` — Chronos-2 technical report (arXiv:2510.15821).
  TSI/TCM mentioned only in §4.1 (2 bullets, no pseudocode).
- `code_kernelsynth/kernel-synth.py` — public reference code for KernelSynth
  at commit `32111085d85de6cc17d0ea4dd08adba324f57590` of
  `amazon-science/chronos-forecasting`. Used as a structural template for how
  a Chronos-compatible synth generator is plumbed (arrow writer, length=1024,
  joblib parallelism).
- `blog_amazon_chronos2.md` — Amazon Science blog: Introducing Chronos-2.
- `blog_amazon_chronos_v1.md` — Amazon Science code-and-datasets page for
  original Chronos.
- `blog_thedataguy_chronos2.md` — Third-party overview of Chronos-2.
