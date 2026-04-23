# GIFT-Eval: A Benchmark for General Time Series Forecasting Model Evaluation

Source: https://www.salesforce.com/blog/gift-eval-time-series-benchmark/
Fetched: 2026-04-23

## Overview

Salesforce AI Research introduced GIFT-Eval, a comprehensive benchmark designed for evaluating time series forecasting models, particularly foundation models. The benchmark addresses gaps in existing resources by providing diverse, high-quality datasets for fair model comparison.

## Benchmark Composition

**Train/Test Component:**
- 28 datasets
- 144,000 time series
- 177 million data points
- Coverage across multiple domains, frequencies, and univariate/multivariate settings

**Pretraining Dataset:**
- 230 billion data points
- 88 datasets
- Designed to prevent data leakage

## Key Characteristics Analyzed

The datasets were categorized across four primary time series characteristics:

1. **Domain**: Finance, healthcare, web/cloud operations, energy, transport, and other sectors
2. **Frequency**: Second-level through yearly granularity (10 distinct frequencies)
3. **Prediction Length**: Short-term to long-term forecasts
4. **Variate Count**: Both univariate and multivariate scenarios

Additionally, six statistical features were evaluated:
- Trend
- Seasonal strength
- Entropy
- Hurst exponent
- Stability
- Lumpiness

## Experimental Results Summary

The benchmark evaluated 17 models spanning three categories: traditional statistical approaches (ARIMA, Theta), deep learning models (PatchTST, iTransformer), and foundation models (Moirai, Chronos).

### Key Findings

**Domain Performance:** Foundation models generally outperformed traditional and deep learning approaches across most domains. However, they struggled with Web/CloudOps and Transport domains characterized by "high entropy, low trend, and lumpiness."

**Prediction Length:** "Foundation models excel in short-term forecasts" but showed declining performance for medium and long-term predictions. Deep learning models demonstrated superior capabilities for extended forecast horizons.

**Frequency Analysis:** Statistical models led in highest-frequency data (second-level). Deep learning dominated minutely and hourly frequencies. Foundation models excelled with lower frequencies (daily to yearly), leveraging pretraining for broader pattern recognition.

**Multivariate vs. Univariate:** Deep learning outperformed all approaches in multivariate settings, while foundation models dominated univariate scenarios — particularly the large variant of Moirai.

**Overall Performance:** PatchTST emerged as the top performer across all metrics, while Moirai Large consistently ranked second. The scaling law (larger models perform better) held only in select domains like energy and univariate forecasting.

## Significance

The authors note that comparable benchmarks in NLP like GLUE or MMLU have driven field advancement. GIFT-Eval aims to provide similar comprehensive resources for time series forecasting, facilitating development of more robust foundation models.

## Accessibility

- Research paper on arXiv: https://arxiv.org/abs/2410.10393
- Code on GitHub: https://github.com/SalesforceAIResearch/gift-eval
- Datasets on Hugging Face: https://huggingface.co/datasets/Salesforce/GiftEval
- Pretraining data: https://huggingface.co/datasets/Salesforce/GiftEvalPretrain
- Public leaderboard: https://huggingface.co/spaces/Salesforce/GIFT-Eval
