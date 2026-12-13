# Fuzzy-LSTM Fusion for Multi-Horizon IoT Flood Early Warning: Preprocessing and Evaluation Code

This repository holds the preprocessing and evaluation scripts for the paper

> L. Rahmah, M. U. H. Al-Rasyid, and S. Sukaridhoto, "Decision-Level and Feature-Level Fuzzy-LSTM Fusion for Multi-Horizon IoT Flood Early Warning," *Jurnal RESTI (Rekayasa Sistem dan Teknologi Informasi)*, 2026 (under review).

With these scripts you can rebuild the data split and warning thresholds. You can also recompute Tables 6, 7, and 8 of the paper from the saved test-period forecasts.

## Contents

```
src/preprocessing.py   data cleaning, features, chronological 70/15/15 split,
                       training-only thresholds and scaling, 7-day sliding windows
src/metrics.py         RMSE, MAE, MBE, NSE, KGE, POD, FAR, CSI, event lead time,
                       Diebold-Mariano test, moving-block bootstrap
src/evaluate.py        rebuilds Tables 6, 7 and 8 and the DM tests from predictions/
predictions/           test_predictions.csv.gz: test-period forecasts (737 issue days
                       from 20 Jul 2015) of every model, horizon (H+1, H+3, H+7) and seed
results/               tables produced by src/evaluate.py
data/                  place River_Arno.csv here (not redistributed, see data/README.md)
```

The model training code and the fuzzy inference system implementation are not included. For each issue day, the prediction file stores the fuzzy risk score and hazard status (`fis_risk_t`, `fis_sev_t`), so every warning scheme can be re-scored without them. The FIS design is described in Section 2 of the paper.

## Data

The River Arno records come from the public **Acea Smart Water Analytics** collection on Kaggle:
https://www.kaggle.com/competitions/acea-water-prediction

Download `River_Arno.csv` and copy it into `data/`.

## Usage

```bash
pip install -r requirements.txt

# split, thresholds and sample counts
python src/preprocessing.py --data data/River_Arno.csv

# recompute the evaluation tables
python src/evaluate.py --data data/River_Arno.csv
```

Expected preprocessing output:

| Item | Value |
|---|---|
| Daily rows after cleaning | 4956 |
| Train / validation / test | 2004-01-07 to 2013-07-06 / 2013-07-07 to 2015-07-19 / 2015-07-20 to 2017-08-03 |
| Alert threshold (P90 of training level) | 220.0 cm |
| Danger threshold (P95 of training level) | 261.6 cm |
| Test issue days per horizon | 737 |

## Prediction file format

`predictions/test_predictions.csv.gz` has one row per model, fuzzy-input flag, horizon, seed, and issue day.

- `model`: Persistence, Ridge, SVR, RF, RNN, GRU, LSTM, or BiLSTM.
- `fis_input`: 1 if the fuzzy risk score was an extra input (feature-level fusion), otherwise 0.
- `horizon`: forecast horizon in days.
- `seed`: random seed (42, 123, 2024, 7, 99). The deterministic models have a single seed.

| Column | Meaning |
|---|---|
| `t` | row index of the issue day in the preprocessed series |
| `issue_date`, `target_date` | forecast issue day and target day (`issue_date` + h) |
| `level_t` | observed level on the issue day (cm) |
| `y_true`, `y_pred` | observed and forecast level on the target day (cm) |
| `fis_risk_t`, `fis_sev_t` | fuzzy risk score (0–100) and hazard status (0 Safe, 1 Alert, 2 Danger) on the issue day |

## Warning schemes

| Scheme | Final hazard status |
|---|---|
| Persistence | status of today's observed level |
| FIS only | fuzzy status |
| LSTM only | status of the LSTM forecast |
| Feature-level | status of the LSTM forecast with the fuzzy risk as input |
| Decision-level (Fuzzy-LSTM) | max(fuzzy status, LSTM status) |
| Feature + decision | max(fuzzy status, status of the feature-level forecast) |
| Control | max(status of today's level, LSTM status) |

Scores are computed per seed and then averaged over the five seeds. The bootstrap resamples 14-day blocks of the 737 test issue days 1,000 times (random seed 42).

## License

Code: MIT License (see `LICENSE`). The River Arno data remain subject to the terms of the Kaggle source.

## Contact

M. Udin Harun Al-Rasyid (corresponding author), Politeknik Elektronika Negeri Surabaya, Indonesia.
