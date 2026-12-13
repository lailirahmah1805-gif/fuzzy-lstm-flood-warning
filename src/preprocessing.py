"""
Preprocessing for the River Arno flood early warning experiments.

Reproduces the data pipeline described in Section 2 of the paper:
  * daily records of the Acea Smart Water Analytics "River_Arno.csv" file,
    study window 2004-01-01 to 2017-08-03;
  * time interpolation of short gaps (at most 5 consecutive days);
  * features: total rainfall of five upstream stations, its 3- and 7-day
    rolling sums, air temperature (Firenze) and the water level at
    Nave di Rosano (converted from metres to centimetres);
  * one chronological split, 70 % train / 15 % validation / 15 % test;
  * Alert and Danger thresholds = 90th and 95th percentiles of the
    TRAINING water level (no information from validation/test is used);
  * Min-Max scaling fitted on the training rows only;
  * sliding windows of 7 days, with the same issue days for every horizon.

Usage:
    python src/preprocessing.py --data data/River_Arno.csv
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

STATIONS = ['Rainfall_Le_Croci', 'Rainfall_Cavallina', 'Rainfall_S_Agata',
            'Rainfall_Mangona', 'Rainfall_S_Piero']
TEMP_COL = 'Temperature_Firenze'
LEVEL_COL = 'Hydrometry_Nave_di_Rosano'
WINDOW_START = '2004-01-01'
WINDOW_END = '2017-08-03'

LOOKBACK = 7
HORIZONS = [1, 3, 7]
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
SEVERITY_PCTS = (90, 95)          # Alert >= P90, Danger >= P95 of the training level
BASE_FEATURES = ['Rain_Total', 'Rain_Roll3', 'Rain_Roll7', 'Temperature', 'Level']

DEFAULT_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            'data', 'River_Arno.csv')


def load_features(path=DEFAULT_DATA):
    """Read the raw CSV and build the daily feature table (level in cm)."""
    if not os.path.exists(path):
        raise SystemExit(f'{path} not found. Download River_Arno.csv from '
                         'https://www.kaggle.com/competitions/acea-water-prediction '
                         'and place it in data/ (or pass --data).')
    raw = pd.read_csv(path, encoding='utf-8-sig')
    raw['Date'] = pd.to_datetime(raw['Date'], format='%d/%m/%Y')
    cols = STATIONS + [TEMP_COL, LEVEL_COL]
    df = raw.sort_values('Date')
    df = df[(df['Date'] >= WINDOW_START) & (df['Date'] <= WINDOW_END)][['Date'] + cols]
    df = df.set_index('Date')
    df[cols] = df[cols].interpolate(method='time', limit=5)
    df = df.dropna().reset_index()

    out = pd.DataFrame({'Date': df['Date']})
    out['Rain_Total'] = df[STATIONS].sum(axis=1)
    out['Rain_Roll3'] = out['Rain_Total'].rolling(3).sum()
    out['Rain_Roll7'] = out['Rain_Total'].rolling(7).sum()
    out['Temperature'] = df[TEMP_COL]
    out['Level'] = df[LEVEL_COL] * 100.0  # metres -> cm
    return out.dropna().reset_index(drop=True)


def prepare_data(path=DEFAULT_DATA):
    """Features, chronological split, training-only thresholds and scaler."""
    df = load_features(path)
    n = len(df)
    train_end = int(n * TRAIN_RATIO)
    val_end = int(n * (TRAIN_RATIO + VAL_RATIO))
    train = df.iloc[:train_end]

    t_alert, t_danger = np.percentile(train['Level'].values, SEVERITY_PCTS)
    scaler = MinMaxScaler().fit(train[BASE_FEATURES].values)

    return {
        'df': df,
        'scaled': scaler.transform(df[BASE_FEATURES].values),
        'N': n,
        'train_end': train_end,
        'val_end': val_end,
        't_alert': float(t_alert),
        't_danger': float(t_danger),
    }


def severity(level_cm, D):
    """0 = Safe, 1 = Alert, 2 = Danger."""
    return np.where(level_cm >= D['t_danger'], 2, np.where(level_cm >= D['t_alert'], 1, 0))


def make_samples(D, h):
    """Sliding windows (LOOKBACK days) for horizon h, split into train/val/test.
    The issue days t are the same for every horizon so that all models are
    scored on identical test days."""
    F = D['scaled']
    level = D['df']['Level'].values
    t_all = np.arange(LOOKBACK - 1, D['N'] - max(HORIZONS))
    X = np.stack([F[t - LOOKBACK + 1:t + 1] for t in t_all])
    masks = {
        'train': t_all + h < D['train_end'],
        'val': (t_all >= D['train_end']) & (t_all + h < D['val_end']),
        'test': t_all >= D['val_end'],
    }
    return {name: {'X': X[m], 'y': level[t_all[m] + h], 'level_t': level[t_all[m]], 't': t_all[m]}
            for name, m in masks.items()}


def summary(D):
    df = D['df']
    test = df.iloc[D['val_end']:]
    return {
        'n_rows': D['N'],
        'train': [str(df['Date'].iloc[0].date()), str(df['Date'].iloc[D['train_end'] - 1].date())],
        'val': [str(df['Date'].iloc[D['train_end']].date()), str(df['Date'].iloc[D['val_end'] - 1].date())],
        'test': [str(df['Date'].iloc[D['val_end']].date()), str(df['Date'].iloc[-1].date())],
        'threshold_alert_cm': round(D['t_alert'], 2),
        'threshold_danger_cm': round(D['t_danger'], 2),
        'test_days_alert_or_above': int((test['Level'] >= D['t_alert']).sum()),
        'test_days_danger': int((test['Level'] >= D['t_danger']).sum()),
    }


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default=DEFAULT_DATA, help='path to River_Arno.csv')
    args = ap.parse_args()
    D = prepare_data(args.data)
    print(json.dumps(summary(D), indent=2))
    for h in HORIZONS:
        S = make_samples(D, h)
        print(f"H+{h}: " + ', '.join(f"{k} {v['X'].shape}" for k, v in S.items()))
