# DeepVol

**Does Temporal Structure Earn Its Keep?**  
*Short-Horizon Volatility Forecasting from Limit Order Book Data*

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white)
![LightGBM](https://img.shields.io/badge/ML-LightGBM-4C9F70)
![Research](https://img.shields.io/badge/Research-Quantitative%20Finance-334155)

DeepVol investigates whether learned temporal patterns and cross-stock market information improve short-horizon realized volatility forecasts beyond engineered summary features.

Using historical order-book and trade data, we compare statistical baselines, traditional machine learning, standalone deep learning architectures, and multi-input neural networks under a common validation protocol.

[Read the full research report (PDF)](documentation/DeepVol_Final_Report.pdf) · [Reproduce the experiments](documentation/reproduction.md)

## Key findings

| Metric | Result |
|---|---:|
| Stock-time examples | 428,932 |
| Anonymous stocks | 112 |
| Model configurations evaluated | 11 |
| Original reported validation RMSPE | **0.2447** |
| Latest saved final-model RMSPE | **0.2454** |
| RMSPE reduction vs. persistence (original / latest) | **26.2% / 26.0%** |

The standalone ANN outperformed every standalone sequence model. Combining engineered summaries with CNN-based temporal features improved results further, and adding cross-stock context produced the lowest validation error.

**Main takeaway:** Complementary sources of information mattered more than architectural complexity alone in our experiments.

## Problem formulation

Given the preceding 10 minutes of order-book and trade activity for a stock, predict its realized volatility over the next 10 minutes.

Realized volatility measures the magnitude of price fluctuations, regardless of direction. Accurate forecasts can support risk management, option pricing, and market making.

The dataset is the [Optiver Realized Volatility Prediction competition](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction) (Kaggle, 2021). Each example corresponds to one stock and one anonymized market period (`time_id`).

## Data representations

| Representation | Shape per example | Description |
|---|---|---|
| A0 summary | 16 | Full-window engineered statistics and stock ID |
| A1 summary | 24 | A0 plus eight recent 300-second statistics |
| Temporal sequence | 60 × 8 | Sixty 10-second bins with eight market features |
| Cross-stock context | 21 | Leave-one-stock-out averages from the same observed market period |
| Final summary branch | 45 | A1 summary plus cross-stock context |

Summary features include weighted average price (WAP), bid-ask spread, order-book imbalance, realized volatility, order-book activity, and trading statistics.

The eight temporal channels are WAP, spread, imbalance, bid size, ask size, book activity, trade volume, and trade activity. The 10-second bin size is a design choice, not an empirically established optimum.

Market context excludes the current stock and uses observed input features, not future volatility targets.

## Final model architecture

```mermaid
flowchart TD
    A["24 stock summary inputs"] --> C["45 combined inputs"]
    B["21 cross-stock inputs"] --> C
    C --> D["Dense 64 · ReLU"]
    D --> E["Dense 32 · ReLU"]
    F["60 × 8 temporal sequence"] --> G["Conv1D 32 · Max pooling"]
    G --> H["Conv1D 64 · Global average pooling"]
    H --> I["Dense 32 · ReLU"]
    E --> J["Concatenate · 64 features"]
    I --> J
    J --> K["Dense 32 · ReLU"]
    K --> L["Dense 1 · Softplus"]
    L --> M["Next-10-minute realized volatility"]
```

The ANN branch learns from engineered stock and market statistics; the CNN branch learns local temporal patterns. Both branches are trained jointly to predict a single positive volatility value.

## Experimental results

All configurations use the same grouped validation split and are compared using root mean square percentage error (RMSPE). Lower values are better.

| Rank | Model | Validation RMSPE |
|---:|---|---:|
| 1 | **Hybrid ANN + CNN + Market Context** | **0.2447** |
| 2 | Hybrid ANN + CNN | 0.2657 |
| 3 | ANN | 0.2726 |
| 4 | LightGBM A1 | 0.2782 |
| 5 | LightGBM A0 | 0.2836 |
| 6 | Transformer | 0.2862 |
| 7 | 1D CNN | 0.2863 |
| 8 | CNN-LSTM | 0.3008 |
| 9 | LSTM | 0.3032 |
| 10 | Ridge regression | 0.3249 |
| 11 | Persistence baseline | 0.3314 |

The persistence baseline forecasts future volatility using current realized volatility without fitting a model.

The table above reflects the original reported research comparison. The published final notebook contains a later training run (0.24535851 vs. the originally reported 0.24467261). Both are internal validation results.

![Latest saved model comparison](results/model_comparison.png)

[Detailed results](results/README.md) · [Model comparison CSV](results/model_comparison.csv) · [Final model runs](results/final_model_runs.csv)

### Incremental comparison (original research run)

| Comparison | Relative reduction in RMSPE |
|---|---:|
| LightGBM A0 → A1 | 1.9% |
| ANN → Hybrid ANN + CNN | 2.6% |
| Hybrid → Hybrid + Market | 7.9% |
| Persistence → Final hybrid | 26.2% |

## Evaluation methodology

- Grouped 80/20 split by `time_id`, with no market-period overlap between training and validation.
- Training: 343,143 examples; validation: 85,789 examples.
- Input scaling fitted on training data only.
- Neural-network experiments use Adam, MSE training loss, positive Softplus outputs, and early stopping where configured.
- RMSPE is the final comparison metric and the original competition metric.

RMSPE measures squared relative prediction errors, which is useful when stocks have different volatility levels.

## Technology stack

Python · NumPy · Pandas · Scikit-learn · LightGBM · TensorFlow/Keras · Jupyter Notebooks · Google Colab

## Research limitations and future work

This project is a controlled empirical comparison of existing methods, not a claim of architectural novelty. Results are from internal validation on one grouped split and one seed, not causal or live production performance estimates. The final architecture assumes same-window observations from other stocks are available at prediction time.

Future directions include grouped cross-validation, multiple random seeds, an untouched test set, alternative temporal bin sizes, richer temporal features, weighted cross-stock context, and evaluation across low-, medium-, and high-volatility regimes.

## Repository and reproducibility

The eight original executed notebooks are available in order:

1. [Understanding the data](notebooks/01_Understanding_Data.ipynb)
2. [Feature engineering, baselines and ANN](notebooks/02_Feature_Engineering_ANN.ipynb)
3. [1D CNN and sequence generation](notebooks/03_1D_CNN.ipynb)
4. [LSTM](notebooks/04_LSTM.ipynb)
5. [CNN-LSTM](notebooks/05_CNN_LSTM.ipynb)
6. [Transformer](notebooks/06_Transformer.ipynb)
7. [Hybrid ANN + CNN](notebooks/07_Hybrid_ANN_CNN.ipynb)
8. [Hybrid with cross-stock market features](notebooks/08_Cross_Stock_Market_Features.ipynb)

See the [reproduction guide](documentation/reproduction.md), [dependency list](requirements.txt), and [data access instructions](data/README.md). The research workflow is preserved; this is not yet a deployed production system.

### Prediction examples (latest saved run)

![Stock 0 validation-window predictions](results/stock_0_predictions.png)

The displayed windows are ordered by anonymized time ID, not a verified chronological sequence.

![Actual versus predicted volatility](results/actual_vs_predicted.png)

Obtain the original data directly from the [Optiver competition data page](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/data), subject to its terms. Raw competition data is not included.

## Contributors

- Umair Khan
- Jason Huynh
- Johnbosco Muiruri

Collaborative research project completed for COSC 4337 — Data Science II, University of Houston, Fall 2026.

## References

- [Optiver Realized Volatility Prediction](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction), Kaggle (2021).
- Zhang, Zohren, and Roberts. [DeepLOB: Deep Convolutional Neural Networks for Limit Order Books](https://arxiv.org/abs/1808.03668) (2019).
- Hochreiter and Schmidhuber. [Long Short-Term Memory](https://doi.org/10.1162/neco.1997.9.8.1735) (1997).
- Vaswani et al. [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017).
- Ke et al. [LightGBM: A Highly Efficient Gradient Boosting Decision Tree](https://papers.nips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) (2017).
