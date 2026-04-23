# Reference implementation of TSMixup (TSMix) from:
#
#   Ansari et al., "Chronos: Learning the Language of Time Series",
#   TMLR 10/2024, arXiv:2403.07815, Algorithm 1 (Appendix A).
#
# NOTE: TSMix is NOT released as public code in amazon-science/chronos-forecasting
# (checked main, v1.0.0 - v2.2.2, and the `paper-release` tag, commit
# 32111085d85de6cc17d0ea4dd08adba324f57590, on 2026-04-23). This file is a direct
# transcription of the paper's Algorithm 1 into NumPy for offline reference.
#
# Algorithm 1 (verbatim from paper, §4.1 + Appendix A):
#
#   Inputs: time series datasets {X_1, ..., X_{Nd}},
#           K = 3                       # max number of series to mix
#           alpha = 1.5                 # symmetric Dirichlet concentration
#           (l_min, l_max) = (128, 2048)# output length bounds
#
#   1. k ~ Uniform{1, ..., K}                              # num series to mix
#   2. l ~ Uniform{l_min, ..., l_max}                      # output length
#   3. for i = 1..k:
#        n ~ Uniform{1, ..., Nd}                           # sample dataset
#        x^(i)_{1:l} ~ X_n                                 # sample a series of length l
#        xt^(i)_{1:l} = x^(i)_{1:l} / ( (1/l) * sum_j |x^(i)_j| )   # mean-abs scaling
#   4. [lambda_1, ..., lambda_k] ~ Dir(alpha, ..., alpha)  # symmetric Dirichlet
#   5. return  sum_i lambda_i * xt^(i)_{1:l}
#
# Notes / design decisions the paper fixes explicitly:
#   - Scaling is mean-ABSOLUTE-value scaling (not mean-variance / z-score).
#     x_scaled = x / mean(|x|). This ensures series with very different magnitudes
#     contribute comparably in the convex combination.
#   - Dirichlet is SYMMETRIC (all alpha_i equal to scalar alpha = 1.5).
#     alpha = 1 would be uniform on the simplex; alpha > 1 mildly concentrates
#     weights around the centroid (1/k, ..., 1/k); alpha < 1 pushes toward corners.
#   - k drawn uniformly in {1, ..., K}; paper uses K = 3. The k=1 case degenerates
#     to "just return the scaled series" and is the reason the paper notes original
#     series are represented with probability 1/3.
#   - Augmented length l is a single scalar sampled once per augmentation; all k
#     base series are sampled at that same length l (all windows are L=l).
#   - Each x^(i) is a sub-window of length l sliced from a full series in dataset X_n.
#     Handling of series shorter than l is not detailed in the paper and must be
#     decided at implementation time (reject-sample, pad, or use a pool filtered
#     to length >= l_max).
#   - The paper does not explicitly say whether sampling datasets n is uniform or
#     weighted by dataset size; Algorithm 1 says n ~ U{1, Nd}, i.e. uniform over
#     datasets (mixing probabilities in train.py are a separate per-dataset weight).
#
# Training usage in the paper: 10M TSMix augmentations + 1M KernelSynth, sampled
# 9:1 during training.

from __future__ import annotations

import numpy as np
from typing import Sequence


def mean_abs_scale(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Scale so that mean(|x|) == 1. Equivalent to Algorithm 1 line 6."""
    scale = np.abs(x).mean()
    if scale < eps:
        scale = eps
    return x / scale


def sample_window(series: np.ndarray, length: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a random contiguous window of `length` from a 1-D series.

    If the series is shorter than length, tile it (simple fallback; the paper
    does not specify, so this is an implementation choice).
    """
    n = series.shape[0]
    if n >= length:
        start = int(rng.integers(0, n - length + 1))
        return series[start : start + length].astype(np.float64, copy=True)
    # fallback: tile then truncate
    reps = int(np.ceil(length / n))
    return np.tile(series, reps)[:length].astype(np.float64, copy=True)


def tsmix(
    datasets: Sequence[Sequence[np.ndarray]],
    K: int = 3,
    alpha: float = 1.5,
    l_min: int = 128,
    l_max: int = 2048,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate one TSMixup augmentation.

    Parameters
    ----------
    datasets
        A sequence of datasets; each dataset is a sequence of 1-D np.ndarrays
        (one per series). Matches the paper's {X_1, ..., X_{Nd}} notation.
    K
        Max number of series to mix (paper default: 3).
    alpha
        Symmetric Dirichlet concentration (paper default: 1.5).
    l_min, l_max
        Output length bounds (paper defaults: 128, 2048).
    rng
        Optional numpy Generator for reproducibility.

    Returns
    -------
    np.ndarray of shape (l,), a single augmented series.
    """
    if rng is None:
        rng = np.random.default_rng()
    Nd = len(datasets)
    if Nd == 0:
        raise ValueError("need at least one dataset")

    k = int(rng.integers(1, K + 1))                     # line 1: k ~ U{1,K}
    l = int(rng.integers(l_min, l_max + 1))             # line 2: l ~ U{l_min, l_max}

    scaled = np.empty((k, l), dtype=np.float64)
    for i in range(k):                                   # line 3
        n = int(rng.integers(0, Nd))                     # line 4: sample dataset
        X_n = datasets[n]
        series_idx = int(rng.integers(0, len(X_n)))      # sample a series
        x_i = sample_window(X_n[series_idx], l, rng)     # line 5: sample length-l window
        scaled[i] = mean_abs_scale(x_i)                  # line 6: mean-abs scale

    lam = rng.dirichlet([alpha] * k)                     # line 8: symmetric Dirichlet
    return (lam[:, None] * scaled).sum(axis=0)           # line 9: convex combination


# --- minimal usage example -------------------------------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(0)

    # Fake corpus: two datasets, a few series each.
    t = np.linspace(0, 8 * np.pi, 4096)
    dataset_A = [np.sin(t) + 0.1 * rng.standard_normal(4096) for _ in range(5)]
    dataset_B = [0.5 * t + np.cos(0.3 * t) + 0.1 * rng.standard_normal(4096) for _ in range(3)]

    aug = tsmix([dataset_A, dataset_B], K=3, alpha=1.5, l_min=128, l_max=2048, rng=rng)
    print("augmented series shape:", aug.shape)
    print("mean |x| after scaling+mix =", np.abs(aug).mean())
