# TSMix (TSMixup) — notes

## Public-code status

**NOT released publicly.** Verified on 2026-04-23 against
`amazon-science/chronos-forecasting`:

- repo tree at main, commit `32111085d85de6cc17d0ea4dd08adba324f57590`
- all release tags `v1.0.0` through `v2.2.2`, and the `paper-release` tag
- no file named `tsmix*`, `mixup*`, or containing `dirichlet` / `convex combination`
- `scripts/training/train.py` at main and at `v1.2.0` contains a class
  `ShuffleMixin` and `ChronosDataset` but no TSMixup augmentation logic;
  augmentation is assumed to have happened offline before training, with the
  augmented arrow files fed in via the `training_data_paths` config field.

The only synthetic-data generator in the repo is `scripts/kernel-synth.py`
(KernelSynth) — copied separately to `sources/chronos2/code_kernelsynth/`.

So for offline implementation we work from the paper (Algorithm 1) only.

## Upstream reference

- Paper: Ansari et al., "Chronos: Learning the Language of Time Series",
  TMLR, Oct 2024. arXiv:2403.07815. PDF saved at
  `sources/chronos2/paper_chronos_v1.pdf` (Algorithm 1 is in Appendix A,
  p. 29 of the PDF).

## Algorithm (Algorithm 1, verbatim)

Inputs:
- Time series datasets `{X_1, ..., X_{Nd}}`
- `K = 3` — max number of series to mix
- `alpha = 1.5` — symmetric Dirichlet concentration
- `(l_min, l_max) = (128, 2048)` — output length bounds

Steps:
1. `k ~ Uniform{1, ..., K}` (number of series to mix this draw)
2. `l ~ Uniform{l_min, ..., l_max}` (augmented output length)
3. For `i = 1..k`:
   - `n ~ Uniform{1, ..., Nd}` (sample a dataset index)
   - `x^(i)_{1:l} ~ X_n` (sample a length-`l` series from dataset `n`)
   - `xt^(i)_{1:l} = x^(i)_{1:l} / ((1/l) * sum_j |x^(i)_j|)` — **mean-absolute-value scaling**
4. `[lambda_1, ..., lambda_k] ~ Dir(alpha, ..., alpha)` (symmetric Dirichlet)
5. Return `sum_i lambda_i * xt^(i)_{1:l}`

## Design points the paper fixes explicitly

- **Scaling is mean-ABS**, not mean-variance / z-score. `x_scaled = x / mean(|x|)`.
  Chosen so series with very different magnitudes contribute comparably in the
  convex combination, and small and large values are given equal importance
  (§4.1).
- **Symmetric Dirichlet, alpha = 1.5.** alpha=1 is uniform on simplex; alpha>1
  mildly pulls toward centroid (1/k,...,1/k); alpha<1 pulls toward corners.
- **K = 3** used in the paper's main run. The paper explicitly notes this gives
  original (unmixed) series probability 1/3 since `k=1` is a valid draw.
- **All k source windows share the same length l** (sampled once per augmentation).
- Training corpus: **10M TSMixup augmentations** drawn from 28 training datasets,
  combined **9:1 with 1M KernelSynth synthetic series** during training.

## Ambiguities / implementation-time judgment calls

- The paper does not specify:
  - How to handle series shorter than the sampled `l` (reject-sample, pad, tile,
    or pre-filter corpus to `len >= l_max`).
  - Whether dataset selection `n ~ U{1, Nd}` is uniform over datasets or
    size-weighted. The algorithm explicitly says uniform; separate per-dataset
    mixing probabilities in `train.py` are a different knob applied when
    reading the resulting arrow file, not inside TSMix.
  - What to do when a sampled series is constant / all-zero (mean |x| == 0).
    The reference implementation uses an `eps` floor.

## Dependencies

Pure numpy. No special libs required for the core algorithm. Optional:
- `gluonts.dataset.arrow.ArrowWriter` if you want to dump to the same arrow
  format KernelSynth uses (so the resulting dataset is drop-in compatible
  with Chronos training configs).

## Minimal usage example

See `code/tsmix_reference.py`. Essence:

```python
import numpy as np
from tsmix_reference import tsmix

rng = np.random.default_rng(0)
datasets = [list_of_np_arrays_for_corpus_1, list_of_np_arrays_for_corpus_2, ...]

aug = tsmix(datasets, K=3, alpha=1.5, l_min=128, l_max=2048, rng=rng)
# aug.shape = (l,)  with 128 <= l <= 2048
```

To produce 10M augmentations offline, wrap this in a loop / joblib.Parallel
and dump via `gluonts.dataset.arrow.ArrowWriter` — same pattern as
`kernel-synth.py`.
