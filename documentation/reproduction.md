# Reproducing the research experiments

## Runtime

The original executed notebooks use Google Colab and Google Drive. A GPU runtime is recommended for neural-network training. Allow sufficient memory and storage for the competition data and feature caches. The root [requirements.txt](../requirements.txt) lists the principal dependencies, but is not a frozen historical environment or a tested standalone installation. Colab supplies its own runtime and google.colab package. Some notebooks install or upgrade dependencies in setup cells.

## Dataset and authentication

Sign in to Kaggle, accept the applicable [competition rules](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/rules), and obtain your own API token. Enter it only at the masked getpass() prompt. Never commit credentials. Follow the download and extraction cells. Inspect paths and skip redundant downloads when the data is already available.

- Raw data: `/content/optiver_data`
- Project folder: `/content/drive/MyDrive/DeepVol`
- Persistent cache: `/content/drive/MyDrive/DeepVol/cache`

Create the project/cache directories if necessary. Raw competition data and generated caches are not distributed here.

## Execution order

Run each notebook in numeric order, keeping the same Drive project path.

| Part | Notebook | Inputs |
|---|---|---|
| 1 | [Understanding the data](../notebooks/01_Understanding_Data.ipynb) | Raw competition data |
| 2 | [Feature engineering, baselines and ANN](../notebooks/02_Feature_Engineering_ANN.ipynb) | Raw competition data |
| 3 | [1D CNN and sequence generation](../notebooks/03_1D_CNN.ipynb) | Raw competition data |
| 4 | [LSTM](../notebooks/04_LSTM.ipynb) | Part 03 sequence cache |
| 5 | [CNN-LSTM](../notebooks/05_CNN_LSTM.ipynb) | Part 03 sequence cache |
| 6 | [Transformer](../notebooks/06_Transformer.ipynb) | Part 03 sequence cache |
| 7 | [Hybrid ANN + CNN](../notebooks/07_Hybrid_ANN_CNN.ipynb) | Part 02 summary cache and Part 03 sequence cache |
| 8 | [Hybrid with cross-stock market features](../notebooks/08_Cross_Stock_Market_Features.ipynb) | Part 02 summary cache and Part 03 sequence cache |

Part 02 creates `deepvol_features_part2.parquet`. Part 03 creates `deepvol_sequences_10s.npy` and `deepvol_sequences_10s_metadata.parquet`. These artifacts reside in the cache directory. Rebuild derived caches consistently if preprocessing changes; verify stock/time identifier alignment before training.

## Evaluation

Use the grouped 80/20 split with seed 4337 and time_id as the grouping variable. Expected counts: 343,143 training examples and 85,789 validation examples, with no shared time IDs. Fit scaling on training data only. Compare internal validation RMSPE (lower is better).

The original reported final model scored 0.24467261; the latest saved notebook run scored 0.24535851. These are two recorded runs, not a systematic multi-seed benchmark. Hardware and software differences and training nondeterminism can affect reruns. Exact environment reconstruction and identical scores are not guaranteed.

The Stock 0 chart orders selected held-out windows by anonymized time ID, not an established chronological timeline.

## Known limitations

- Original Colab-specific paths are retained.
- Historical dependency versions were not fully frozen.
- The sequence construction warrants a follow-up check of trade-only bins.
- Validation was also used during model development and early stopping; independent out-of-sample evaluation remains future work.
- Production pipelines, automated tests, serving and monitoring are planned extensions, not current capabilities.
