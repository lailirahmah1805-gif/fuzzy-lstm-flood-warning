"""
Recompute the evaluation tables of the paper from the saved test-period
forecasts in predictions/.

    python src/evaluate.py --data data/River_Arno.csv

Writes to results/:
    table6_regression.csv   RMSE, MAE, MBE, NSE, KGE per model and horizon (Table 6)
    table7_warning.csv      POD, FAR, CSI and events warned >= 1 day ahead
                            for the seven warning schemes (Table 7)
    table8_bootstrap.csv    moving-block bootstrap 95 % intervals at H+3 (Table 8)
    bootstrap_paired_csi.csv paired CSI differences (decision-level minus other)
    dm_tests.csv            Diebold-Mariano tests against persistence
    warning_runs.csv        every scheme x seed x level (raw)

Predictions: predictions/test_predictions.csv.gz, one row per model, fuzzy-input
flag, horizon, seed and issue day, with columns
    model, fis_input, horizon, seed
    t           row index of the issue day in the preprocessed series
    issue_date, target_date
    level_t     observed level on the issue day (cm)
    y_true      observed level on the target day (cm)
    y_pred      forecast level on the target day (cm)
    fis_risk_t  fuzzy risk score on the issue day (0-100)
    fis_sev_t   fuzzy hazard status on the issue day (0 Safe, 1 Alert, 2 Danger)
fis_input = 1 means the fuzzy risk score was an extra model input (feature-level fusion).
"""
import argparse
import os

import numpy as np
import pandas as pd

from metrics import reg_metrics, binary_metrics, event_lead_times, dm_test, block_bootstrap_indices
from preprocessing import prepare_data, severity, DEFAULT_DATA

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_ORDER = ['Persistence', 'Ridge', 'SVR', 'RF', 'RNN', 'GRU', 'LSTM', 'BiLSTM']
LEVELS = [('Danger', 2, 't_danger'), ('Alert+', 1, 't_alert')]
SCHEME_ORDER = ['Persistence', 'FIS only', 'LSTM only', 'Feature-level',
                'Decision-level (Fuzzy-LSTM)', 'Feature + decision', 'Control']


def load_predictions(path):
    """Return {(model, fis_input, horizon, seed): DataFrame} sorted by issue day."""
    if not os.path.exists(path):
        raise SystemExit(f'{path} not found')
    allp = pd.read_csv(path)
    keys = ['model', 'fis_input', 'horizon', 'seed']
    return {tuple(int(v) if isinstance(v, (np.integer,)) else v for v in k):
            g.drop(columns=keys).sort_values('t').reset_index(drop=True)
            for k, g in allp.groupby(keys, sort=False)}


def scheme_severities(P0, P1, D):
    """Final hazard status of every scheme (Table 4 of the paper).
    P0: forecaster without the fuzzy input, P1: with it (feature-level)."""
    s0 = severity(P0['y_pred'].values, D)
    s1 = severity(P1['y_pred'].values, D)
    fis = P0['fis_sev_t'].values
    obs = severity(P0['level_t'].values, D)
    return {
        'LSTM only': s0,
        'Feature-level': s1,
        'Decision-level (Fuzzy-LSTM)': np.maximum(s0, fis),
        'Feature + decision': np.maximum(s1, fis),
        'Control': np.maximum(s0, obs),
    }


def regression_table(preds):
    rows = []
    for (m, f, h, s), P in preds.items():
        rows.append({'horizon': h, 'model': m, 'fis_input': f, 'seed': s,
                     **reg_metrics(P['y_true'].values, P['y_pred'].values)})
    runs = pd.DataFrame(rows)
    tab = runs.groupby(['horizon', 'model', 'fis_input'])[['RMSE', 'MAE', 'MBE', 'NSE', 'KGE']].agg(['mean', 'std'])
    tab.columns = [f'{a}_{b}' for a, b in tab.columns]
    tab = tab.reset_index()
    tab['n_seeds'] = runs.groupby(['horizon', 'model', 'fis_input']).size().values
    tab['_r'] = tab['model'].map({m: i for i, m in enumerate(MODEL_ORDER)})
    return tab.sort_values(['horizon', 'fis_input', '_r']).drop(columns='_r')


def warning_tables(preds, D, model):
    level_series = D['df']['Level'].values
    rows = []
    horizons = sorted({k[2] for k in preds})
    for h in horizons:
        ref = preds[('Persistence', 0, h, 42)] if ('Persistence', 0, h, 42) in preds else \
            next(P for k, P in preds.items() if k[0] == 'Persistence' and k[2] == h)
        truth = severity(ref['y_true'].values, D)
        runs = [('Persistence', 0, severity(ref['level_t'].values, D)),
                ('FIS only', 0, ref['fis_sev_t'].values)]
        for s in sorted({k[3] for k in preds if k[0] == model and k[2] == h}):
            for name, sev in scheme_severities(preds[(model, 0, h, s)], preds[(model, 1, h, s)], D).items():
                runs.append((name, s, sev))
        for name, seed, sev in runs:
            for lvl, k, thr in LEVELS:
                rows.append({'horizon': h, 'level': lvl, 'scheme': name, 'seed': seed,
                             **binary_metrics(truth, sev, k),
                             **event_lead_times(level_series, ref['t'].values, sev, h, k, D[thr])})
    runs = pd.DataFrame(rows)
    cols = ['POD', 'FAR', 'CSI', 'events_detected_lead_ge1', 'n_events']
    tab = runs.groupby(['horizon', 'level', 'scheme'])[cols].mean().reset_index()
    tab['_l'] = tab['level'].map({'Danger': 0, 'Alert+': 1})
    tab['_s'] = tab['scheme'].map({s: i for i, s in enumerate(SCHEME_ORDER)})
    tab = tab.sort_values(['horizon', '_l', '_s']).drop(columns=['_l', '_s'])
    return runs, tab


def bootstrap_table(preds, D, model, h=3, block=14, n_boot=1000, seed=42):
    ref = next(P for k, P in preds.items() if k[0] == 'Persistence' and k[2] == h)
    truth = severity(ref['y_true'].values, D)
    seeds = sorted({k[3] for k in preds if k[0] == model and k[2] == h})
    per_seed = {s: scheme_severities(preds[(model, 0, h, s)], preds[(model, 1, h, s)], D) for s in seeds}
    schemes = {
        'LSTM': [per_seed[s]['LSTM only'] for s in seeds],
        'FIS': [ref['fis_sev_t'].values],
        'Fuzzy-LSTM': [per_seed[s]['Decision-level (Fuzzy-LSTM)'] for s in seeds],
        'Control': [per_seed[s]['Control'] for s in seeds],
    }
    idx = block_bootstrap_indices(len(truth), block, n_boot, seed)

    def scores(sev_list, ii, k):
        out = np.array([[binary_metrics(truth[ii], sv[ii], k)[m] for m in ('POD', 'FAR', 'CSI')]
                        for sv in sev_list])
        return np.nanmean(out, axis=0)

    rows, diffs = [], []
    for lvl, k, _ in LEVELS:
        full = {n: scores(v, np.arange(len(truth)), k) for n, v in schemes.items()}
        boot = {n: np.array([scores(v, ii, k) for ii in idx]) for n, v in schemes.items()}
        for n in schemes:
            lo, hi = np.nanpercentile(boot[n], [2.5, 97.5], axis=0)
            rows.append({'level': lvl, 'scheme': n,
                         **{f'{m}': full[n][j] for j, m in enumerate(('POD', 'FAR', 'CSI'))},
                         **{f'{m}_lo': lo[j] for j, m in enumerate(('POD', 'FAR', 'CSI'))},
                         **{f'{m}_hi': hi[j] for j, m in enumerate(('POD', 'FAR', 'CSI'))}})
        for other in ('LSTM', 'Control'):
            d = boot['Fuzzy-LSTM'][:, 2] - boot[other][:, 2]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            diffs.append({'level': lvl, 'comparison': f'CSI Fuzzy-LSTM - {other}',
                          'diff': full['Fuzzy-LSTM'][2] - full[other][2], 'lo': lo, 'hi': hi})
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def dm_table(preds):
    ens = {}
    for (m, f, h, s), P in preds.items():
        ens.setdefault((m, f, h), []).append(P['y_pred'].values)
    ens = {k: np.mean(v, axis=0) for k, v in ens.items()}
    rows = []
    for h in sorted({k[2] for k in preds}):
        ref = next(P for k, P in preds.items() if k[0] == 'Persistence' and k[2] == h)
        y = ref['y_true'].values
        e_pers = ref['level_t'].values - y
        for (m, f, hh), p in ens.items():
            if hh != h or m == 'Persistence':
                continue
            stat, pval = dm_test(p - y, e_pers, h)
            rows.append({'horizon': h, 'comparison': f"{m}{' + FIS input' if f else ''} vs Persistence",
                         'RMSE_A': np.sqrt(np.mean((p - y) ** 2)), 'RMSE_B': np.sqrt(np.mean(e_pers ** 2)),
                         'DM_stat': stat, 'p_value': pval})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default=DEFAULT_DATA, help='path to River_Arno.csv')
    ap.add_argument('--predictions', default=os.path.join(ROOT, 'predictions', 'test_predictions.csv.gz'))
    ap.add_argument('--out-dir', default=os.path.join(ROOT, 'results'))
    ap.add_argument('--model', default='LSTM', help='forecaster used in the warning schemes')
    ap.add_argument('--n-boot', type=int, default=1000)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    D = prepare_data(args.data)
    preds = load_predictions(args.predictions)

    reg = regression_table(preds)
    reg.to_csv(os.path.join(args.out_dir, 'table6_regression.csv'), index=False)
    runs, warn = warning_tables(preds, D, args.model)
    runs.to_csv(os.path.join(args.out_dir, 'warning_runs.csv'), index=False)
    warn.to_csv(os.path.join(args.out_dir, 'table7_warning.csv'), index=False)
    dm_table(preds).to_csv(os.path.join(args.out_dir, 'dm_tests.csv'), index=False)
    boot, diffs = bootstrap_table(preds, D, args.model, n_boot=args.n_boot)
    boot.to_csv(os.path.join(args.out_dir, 'table8_bootstrap.csv'), index=False)
    diffs.to_csv(os.path.join(args.out_dir, 'bootstrap_paired_csi.csv'), index=False)

    pd.set_option('display.width', 160)
    print('Table 6 (no fuzzy input):')
    print(reg[reg['fis_input'] == 0].to_string(index=False, float_format='%.2f'))
    print('\nTable 7:')
    print(warn.to_string(index=False, float_format='%.2f'))
    print('\nTable 8 (H+3):')
    print(boot.to_string(index=False, float_format='%.2f'))
    print(diffs.to_string(index=False, float_format='%.2f'))
    print(f'\nTables written to {args.out_dir}')


if __name__ == '__main__':
    main()
