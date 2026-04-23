# Chronos: Learning the Language of Time Series

Source: https://www.amazon.science/code-and-datasets/chronos-learning-the-language-of-time-series
Retrieved: 2026-04-23

## Overview

Chronos represents a family of pretrained time series forecasting models built on language model architectures. The approach transforms time series data into tokenized sequences through scaling and quantization, enabling language models to learn temporal patterns using cross-entropy loss.

## Key Methodology

The system operates through a novel pipeline:

1. **Tokenization**: Time series are converted into token sequences via "scaling and quantization"
2. **Training**: Language models train on these tokens using cross-entropy loss
3. **Forecasting**: Probabilistic predictions emerge by "sampling multiple future trajectories given the historical context"

## Training Data

Chronos models benefit from extensive pretraining on two data sources:
- Publicly available time series datasets
- Synthetic time series generated using Gaussian processes

## Research Areas

This work falls under the Machine Learning research area and addresses challenges in time series forecasting—a critical task across domains from finance to operations.

## Related Resources

- **Publication**: "Chronos: Learning the language of time series" (arxiv.org/pdf/2403.07815.pdf)
- **Blog Post**: "Adapting language model architectures for time series forecasting"
- **Code Access**: Available through GitHub at amazon-science/chronos-forecasting
- **Tags**: Time series, Large language models (LLMs), Artificial intelligence (AI)

## Team

Chronos was developed by researchers including Abdul Fatir Ansari, Lorenzo Stella, Xiyuan Zhang, and collaborators across Amazon Science, released in 2024.

---

**Note (curator, 2026-04-23):** This page is a stub / index page on Amazon Science;
it does not describe TSMixup in detail. The canonical description of TSMixup and
KernelSynth is in the paper (`paper_chronos_v1.pdf`, §4 and Appendix A Algorithm 1/2).
