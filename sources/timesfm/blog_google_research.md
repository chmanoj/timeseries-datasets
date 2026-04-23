# A Decoder-Only Foundation Model for Time-Series Forecasting

**Posted by Rajat Sen and Yichen Zhou, Google Research**
**February 2, 2024**

Source: https://research.google/blog/a-decoder-only-foundation-model-for-time-series-forecasting/

---

## Overview

TimesFM represents a forecasting model that has been pre-trained on 100 billion real-world time-series data points. The model demonstrates strong zero-shot performance across various public benchmarks spanning different domains and temporal frequencies.

## Quick Links

- Paper (ArXiv)
- GitHub repository
- HuggingFace model hub

## Introduction to Time-Series Forecasting

Time-series forecasting applications span retail, finance, manufacturing, healthcare, and natural sciences. Research shows that "improving demand forecasting accuracy can meaningfully reduce inventory costs and increase revenue" in retail contexts. Deep learning models have gained prominence for handling rich, multivariate time-series data.

The emergence of large foundation language models has inspired similar approaches for time-series work. Unlike traditional forecasters requiring extensive training cycles, foundation models can provide reasonable forecasts on unseen data without additional training, allowing practitioners to "focus on refining forecasts for the actual downstream task."

## Model Architecture

TimesFM employs a decoder-only transformer architecture, treating patches (groups of contiguous time-points) as tokens. Key architectural differences from language models include:

- A multilayer perceptron block with residual connections converts time-series patches into tokens with positional encodings
- Output patch length can exceed input patch length, enabling longer future predictions with fewer generation steps
- This reduces error accumulation compared to equal input-output lengths

## Pretraining Data Strategy

The model's training incorporates two complementary approaches:

**Synthetic data** teaches basic temporal patterns through statistical models and physical simulations. **Real-world data** comes from curated public datasets, including Google Trends and Wikipedia Pageviews, which "nicely mirrors trends and patterns in many other real-world time series."

## Performance Results

Zero-shot evaluations on the Monash Forecasting Archive show TimesFM outperforming statistical methods like ARIMA and matching or exceeding deep learning models explicitly trained on target datasets. The model demonstrates competitive performance on long-horizon forecasting benchmarks (ETT datasets), matching supervised PatchTST approaches while operating at substantially smaller scale (200M parameters).

## Acknowledgments

The work involved collaboration across Google Research and Google Cloud teams.
