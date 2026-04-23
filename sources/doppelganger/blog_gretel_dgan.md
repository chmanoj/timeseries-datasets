# Create Synthetic Time-series Data with DoppelGANger and PyTorch

Source: Gretel.ai blog (original URL `https://gretel.ai/blog/create-synthetic-time-series-with-doppelganger-and-pytorch` returns 404 at fetch time on 2026-04-23). Content below is the **KDnuggets mirror of the same article** (Kendrick Boyd, Principal ML Engineer at Gretel.ai, 2022-06), supplemented with the official Gretel Synthetics docs page (`https://synthetics.docs.gretel.ai/en/latest/models/timeseries_dgan.html`).

Fetched: 2026-04-23.

---

## Overview

This article by Kendrick Boyd (Principal ML Engineer at Gretel.ai) introduces DoppelGANger, a generative adversarial network designed for synthetic time-series generation. The piece announces Gretel's PyTorch reimplementation of the model, originally published in the paper "Using GANs for Sharing Networked Time Series Data" by Lin et al. (IMC 2020).

## Key Improvements in DoppelGANger

The model incorporates several time-series-specific enhancements:

- **LSTM-based generation** with batch processing that outputs multiple time points per cell to strengthen temporal dependencies
- **Variable-length sequence support** (planned for PyTorch version)
- **Fixed attributes** for time-invariant data (e.g., stock sector, domain classification)
- **Per-example scaling** to handle datasets with wide value ranges
- **Wasserstein loss with gradient penalty** to reduce mode collapse

## API Usage Examples

### DataFrame Input (Simplified)

```python
df = pd.DataFrame(np.random.random(size=(1000, 30)))
df.columns = pd.date_range("2022-01-01", periods=30)
df["attribute"] = np.random.randint(0, 3, size=1000)

model = DGAN(DGANConfig(
    max_sequence_len=30,
    sample_len=3,
    batch_size=1000,
    epochs=10,
))
model.train_dataframe(
    df,
    df_attribute_columns=["attribute"],
    attribute_types=[OutputType.DISCRETE],
)
synthetic_df = model.generate_dataframe(100)
```

### NumPy Input (Advanced)

```python
attributes = np.random.randint(0, 3, size=(1000, 3))
features = np.random.random(size=(1000, 20, 2))

model = DGAN(DGANConfig(
    max_sequence_len=20,
    sample_len=4,
    batch_size=1000,
    epochs=10,
))
model.train_numpy(
    attributes, features,
    attribute_types=[OutputType.DISCRETE] * 3,
    feature_types=[OutputType.CONTINUOUS] * 2,
)
synthetic_attributes, synthetic_features = model.generate_numpy(1000)
```

## Wikipedia Traffic Validation Results

The PyTorch implementation was tested against the original TensorFlow 1 version using 50,000 Wikipedia pages with 550 days of traffic data.

**Training Performance:**

| Version                          | Time      |
|----------------------------------|-----------|
| TensorFlow 1                     | 12.9 hours |
| PyTorch (batch_size=100)         | 1.6 hours  |
| PyTorch (batch_size=1000)        | 0.3 hours  |

The PyTorch version achieved approximately **40x speedup** while maintaining comparable synthetic data quality.

**Quality Metrics:**

- Attribute distributions closely matched real data distributions
- Time-series midpoint distributions captured scaling variance across pages
- Autocorrelation patterns preserved weekly and yearly traffic seasonality

## Practical Considerations

### Data Structure Requirements

The model expects training data as multiple examples of time series, each with optional fixed attributes and time-varying features. For longer sequences, practitioners may need to segment data using pandas pivot methods or custom preprocessing.

### Hyperparameter Notes

Larger batch sizes (1000) and lower learning rates (1e-4) provided more consistent training convergence than original parameters, particularly for capturing multi-scale temporal patterns.

---

## Supplement: Official Docs Summary

The canonical API (as of commit `d0d3866`):

```python
import numpy as np
from gretel_synthetics.timeseries_dgan.dgan import DGAN
from gretel_synthetics.timeseries_dgan.config import DGANConfig

attributes = np.random.rand(10000, 3)      # (N, num_attributes)
features   = np.random.rand(10000, 20, 2)  # (N, T, num_features)

config = DGANConfig(
    max_sequence_len=20,   # T (must be divisible by sample_len)
    sample_len=5,          # steps emitted per LSTM cell
    batch_size=1000,
    epochs=10,
)

model = DGAN(config)
model.train_numpy(attributes=attributes, features=features)
syn_attrs, syn_feats = model.generate_numpy(1000)
```

Persistence: `model.save("dgan.pt")` and `DGAN.load("dgan.pt")`.

## Available Resources

The implementation is available in the open-source `gretel-synthetics` library on GitHub:
`https://github.com/gretelai/gretel-synthetics/tree/main/src/gretel_synthetics/timeseries_dgan`
