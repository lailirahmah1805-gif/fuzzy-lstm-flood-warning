"""
Evaluation metrics used in the paper.

Regression : RMSE, MAE, MBE (forecast - observation), NSE, KGE
Warning    : POD, FAR, CSI (day-based contingency table at a severity level)
Events     : number of threshold-crossing events warned >= 1 day ahead
Tests      : Diebold-Mariano (Harvey-Leybourne-Newbold correction),
             moving-block bootstrap confidence intervals
"""
import numpy as np
from scipy import stats


# ------------------------------------------------------------------ regression
def reg_metrics(y, p):
    e = p - y
    sd_y, sd_p = np.std(y), np.std(p)
    r = np.corrcoef(y, p)[0, 1] if sd_p > 0 and sd_y > 0 else 0.0
    alpha = sd_p / sd_y if sd_y > 0 else np.nan
    beta = np.mean(p) / np.mean(y) if np.mean(y) != 0 else np.nan
    return {
        'RMSE': float(np.sqrt(np.mean(e ** 2))),
        'MAE': float(np.mean(np.abs(e))),
        'MBE': float(np.mean(e)),
        'NSE': float(1 - np.sum(e ** 2) / np.sum((y - np.mean(y)) ** 2)),
        'KGE': float(1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)),
    }


# ------------------------------------------------------------------ warnings
def _div(num, den):
    return num / den if den > 0 else np.nan


def binary_metrics(truth_sev, pred_sev, k):
    """Contingency scores for 'severity >= k' (k=2 Danger, k=1 Alert or above)."""
    a, p = truth_sev >= k, pred_sev >= k
    tp, fp = int(np.sum(a & p)), int(np.sum(~a & p))
    fn, tn = int(np.sum(a & ~p)), int(np.sum(~a & ~p))
    return {
        'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
        'POD': _div(tp, tp + fn), 'FAR': _div(fp, tp + fp), 'CSI': _div(tp, tp + fp + fn),
    }


def event_lead_times(level, t_issue, warn_sev, h, k, threshold):
    """Onset e = first day the observed level crosses the threshold.
    A warning issued on day d in [e-h, e] counts as a detection;
    lead time = e - earliest such d."""
    warned = dict(zip(t_issue.tolist(), (warn_sev >= k).tolist()))
    t_min, t_max = int(t_issue.min()), int(t_issue.max())
    leads = []
    for e in range(1, len(level)):
        if level[e] >= threshold and level[e - 1] < threshold and e - h >= t_min and e <= t_max:
            hits = [d for d in range(e - h, e + 1) if warned.get(d, False)]
            leads.append(e - min(hits) if hits else -1)
    leads = np.array(leads)
    det = leads[leads >= 0]
    return {
        'n_events': int(len(leads)),
        'events_detected': int(len(det)),
        'events_detected_lead_ge1': int(np.sum(det >= 1)),
        'mean_lead_days': float(det.mean()) if len(det) else np.nan,
    }


# ------------------------------------------------------------------ tests
def dm_test(e1, e2, h):
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold correction,
    squared-error loss. Negative statistic -> forecast 1 is more accurate."""
    d = e1 ** 2 - e2 ** 2
    n = len(d)
    d_bar = d.mean()
    gamma = [np.sum((d[k:] - d_bar) * (d[:n - k] - d_bar)) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        return np.nan, np.nan
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = hln * d_bar / np.sqrt(var)
    return float(stat), float(2 * stats.t.sf(abs(stat), df=n - 1))


def block_bootstrap_indices(n, block=14, n_boot=1000, seed=42):
    """Moving-block bootstrap: each replicate joins randomly chosen blocks of
    `block` consecutive days until it has n days."""
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)
    return idx[:, :n]
