# Introducing Chronos-2: From univariate to universal forecasting

Source: https://www.amazon.science/blog/introducing-chronos-2-from-univariate-to-universal-forecasting
Authors: Abdul Fatir Ansari, Oleksandr Shchur, Jaris Küken
Date: October 20, 2025
Retrieved: 2026-04-23

## Overview

Time series forecasting is crucial to numerous applications in business, science, and engineering. Recently, foundation models have led to a paradigm shift in time series forecasting. Unlike statistical models, which extrapolate from a single time series, or earlier deep-learning models, which were trained on specific tasks, time series foundation models (TSFMs) are trained once on large-scale time series data and then applied across forecasting problems.

## Background on Chronos Models

Since their initial release, Amazon's TSFMs, Chronos and Chronos-Bolt, have been collectively downloaded over 600 million times from Hugging Face, demonstrating the popularity of TSFMs and their applicability to arbitrary forecasting scenarios.

Despite their success, existing TSFMs have a key limitation: they support only univariate forecasting, predicting a single time series at a time. Although univariate forecasting is important, many scenarios require additional capabilities. Real-world forecasting problems often involve predicting multiple coevolving time series simultaneously (_multivariate forecasting_) or incorporating external factors that influence outcomes (_covariate-informed forecasting_). For example, cloud infrastructure metrics such as CPU usage, memory consumption, and storage I/O evolve together and benefit from joint modeling. Likewise, retail demand is heavily influenced by promotional activities, while energy consumption patterns are driven by weather conditions.

## Introducing Chronos-2

We are introducing Chronos-2, a foundation model designed to handle arbitrary forecasting tasks — univariate, multivariate, and covariate informed — in a _zero-shot_ manner. Chronos-2 leverages in-context learning (ICL) to enable these capabilities without additional training.

### Multivariate Forecasting

For multivariate forecasting, Chronos-2 can jointly predict multiple coevolving time series, capturing dependencies that improve overall accuracy. For instance, cloud operations teams can jointly forecast CPU usage, memory consumption, and storage I/O to anticipate resource bottlenecks before they occur.

### Covariate-Informed Forecasting

For covariate-informed forecasting, Chronos-2 can incorporate external factors that influence predictions. The model supports past-only covariates (like historical traffic volume that signals upcoming trends) and known future covariates (like scheduled promotions or weather forecasts). It also handles categorical covariates, such as specific holidays or promotion types. For example, a retailer can forecast demand while accounting for planned promotional campaigns and holiday schedules to optimize inventory levels.

### Enhanced Univariate Capabilities

Chronos-2's enhanced ICL capabilities also improve univariate forecasting by enabling _cross-learning_, where the model shares information across univariate time series, leading to more accurate predictions. This is particularly valuable for cold-start scenarios: a logistics company opening a new distribution center can leverage patterns from existing facilities to generate accurate forecasts, even with minimal operational history.

## Technical Architecture

### The Chronos-2 Pipeline

Input time series (targets and covariates) are first normalized using a robust scaling scheme, after which a time index and mask meta features are added. The resulting sequences are split into non-overlapping patches and mapped to high-dimensional embeddings via a residual network. The core transformer stack operates on these patch embeddings and produces multi-patch quantile outputs corresponding to the future patches masked out in the input.

Each transformer block alternates between time and group attention layers: the time attention layer aggregates information across patches within a single time series, while the group attention layer aggregates information across all series within a group at each patch index.

### Building a Universal TSFM

Building a universal TSFM like Chronos-2 required innovation on two fronts: model architecture and training data. Downstream forecasting tasks differ in their number of dimensions and their semantic content. Since it is impossible to know a priori how the variables will interact in an unseen task, the model must infer these interactions from the available context.

### Group Attention Mechanism

Our _group attention_ mechanism accounts for such interactions through information exchange within arbitrary-sized groups of time series. For example, if Chronos-2 is forecasting cloud metrics, CPU usage patterns can inform memory consumption predictions. Group attention can also factor in covariates, using, say, information from promotional schedules to help predict demand.

## Training and Data

### Addressing Data Scarcity

The training corpus is as critical as the architectural innovations. A universal TSFM must be trained on heterogeneous time series tasks, but high-quality pretraining data with multivariate dependencies and informative covariates is scarce. To address this issue, we rely on synthetic time series data generated by imposing a multivariate structure on time series sampled from base univariate generators.

## Empirical Evaluation

Empirical evaluation confirms that Chronos-2 represents a leap in the capabilities of TSFMs. On the comprehensive time series benchmark fev-bench, which spans a wide range of forecasting tasks — univariate, multivariate, and covariate-informed — Chronos-2 outperforms existing TSFMs by a large margin. The largest gains are seen on covariate-informed tasks, demonstrating Chronos-2's strength in this practically important setting.

On the GIFT-Eval benchmark, Chronos-2 ranks first among pretrained models. Chronos-2 significantly outperforms its predecessor, Chronos-Bolt, achieving a win rate of over 90% in head-to-head comparisons.

## Availability and Impact

The ICL capabilities of Chronos-2 position it as a viable general-purpose forecasting model that can be used "as is" in production pipelines, significantly simplifying them. Chronos-2 is now available open source.

### Resources

- [Chronos-2 model card](https://huggingface.co/amazon/chronos-2)
- [Deploy Chronos-2 on Amazon SageMaker](https://github.com/amazon-science/chronos-forecasting/blob/main/notebooks/deploy-chronos-to-amazon-sagemaker.ipynb)
- [Chronos-2 technical report](https://arxiv.org/abs/2510.15821)
- [Chronos GitHub Repository](https://github.com/amazon-science/chronos-forecasting)
