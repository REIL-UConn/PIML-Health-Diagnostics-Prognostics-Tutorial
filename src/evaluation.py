"""Splits, metrics, bootstrap confidence intervals, and hyperparameter selection within the training cells."""
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .approaches import A2, A3, APPROACHES
from .data import FEATURES, TARGETS

# Training groups of the six extrapolation splits (Table 6); all other cells are test cells
SPLITS = {
    'S1': ['Fresh', 'LLI-1', 'LAM_NE-1'],
    'S2': ['Fresh', 'LLI-1', 'LAM_NE-1', 'LAM_PE_LLI-1', 'LAM_NE_LLI-1', 'All_mode-1'],
    'S3': ['Fresh', 'LLI-1', 'LLI-2', 'LAM_NE-1', 'LAM_NE_LLI-1', 'LAM_NE_LLI-2'],
    'S4': ['Fresh', 'LLI-1', 'LLI-2', 'LAM_PE_LLI-1', 'LAM_PE_LLI-2'],
    'S5': ['Fresh', 'LLI-1', 'LLI-2', 'LAM_NE-1', 'LAM_PE_LLI-1', 'LAM_PE_LLI-2', 'LAM_NE_LLI-1', 'LAM_NE_LLI-2'],
    'S6': ['Fresh'],
}


def split(real, train_groups):
    """Training and test arrays of one split: Xtr, ytr, tr (rows of ``real``), Xte, yte, te."""
    m = real['degradation_mode'].isin(train_groups).to_numpy()
    return SimpleNamespace(Xtr=real.loc[m, FEATURES].to_numpy(), ytr=real.loc[m, TARGETS].to_numpy(), tr=real[m],
                           Xte=real.loc[~m, FEATURES].to_numpy(), yte=real.loc[~m, TARGETS].to_numpy(), te=real[~m])


# ---------------------------------------------------------------------------------------------------------------
# Metrics and bootstrap
# ---------------------------------------------------------------------------------------------------------------
def mape(y, p):
    """MAPE (%) of each target."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    return np.mean(np.abs((y - p) / y), axis=0) * 100


def mae(y, p):
    return np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float)), axis=0)


def point(y, preds, metric=mape):
    """{model: [m_PE, m_NE, LII, average]}."""
    return {k: np.r_[metric(y, p), metric(y, p).mean()] for k, p in preds.items()}


def bootstrap(y, preds, B=5000, seed=0, clusters=None):
    """Resample the test cells (or whole clusters, e.g. degradation groups) with replacement.
    Returns {model: (B, 4)} of MAPE and of MAE for [m_PE, m_NE, LII, average]."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    if clusters is not None:
        clusters = np.asarray(clusters)
        members = [np.flatnonzero(clusters == c) for c in np.unique(clusters)]
    out_mape, out_mae = ({k: np.empty((B, 4)) for k in preds} for _ in range(2))
    P = {k: np.asarray(v, float) for k, v in preds.items()}
    for b in range(B):
        if clusters is None:
            idx = rng.integers(0, len(y), len(y))
        else:
            idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        yt = y[idx]
        for k, yp in P.items():
            e = yt - yp[idx]
            mp, ma = np.mean(np.abs(e / yt), axis=0) * 100, np.mean(np.abs(e), axis=0)
            out_mape[k][b], out_mae[k][b] = np.r_[mp, mp.mean()], np.r_[ma, ma.mean()]
    return out_mape, out_mae


def ci_table(samples, pt, level=0.95):
    """Point value and percentile interval for every model and target."""
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return pd.DataFrame([{'model': k, 'target': t, 'point': pt[k][j],
                          'ci_low': np.percentile(S[:, j], lo), 'ci_high': np.percentile(S[:, j], hi)}
                         for k, S in samples.items() for j, t in enumerate(TARGETS + ['Average'])])


def paired(samples, pairs, col=3):
    """Paired comparison on the same resamples: share of resamples in which A has the lower average MAPE."""
    return pd.DataFrame([{'A': a, 'B': b, 'P(A better than B)': np.mean(samples[a][:, col] - samples[b][:, col] < 0)}
                         for a, b in pairs])


# ---------------------------------------------------------------------------------------------------------------
# Hyperparameter selection within the training cells
# ---------------------------------------------------------------------------------------------------------------
ALPHAS = [0.001, 0.003, 0.01, 0.03, 0.1]
L1S = [0.2, 0.5, 0.8]
W_EXP = [1, 3, 10, 30, 100]


def inner_folds(groups, min_groups=3):
    """Leave-one-group-out within the training cells; leave-one-cell-out if they form fewer than 3 groups."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    if len(uniq) >= min_groups:
        return [(np.flatnonzero(groups != g), np.flatnonzero(groups == g)) for g in uniq]
    n = len(groups)
    return [(np.delete(np.arange(n), i), np.array([i])) for i in range(n)]


def cv_mape(name, ctx, Xtr, ytr, groups, hp):
    """Pooled out-of-fold average MAPE of one approach within the training cells."""
    oof = np.full_like(ytr, np.nan, dtype=float)
    for tr, va in inner_folds(groups):
        oof[va] = APPROACHES[name](ctx, Xtr[tr], ytr[tr], Xtr[va], **hp)
    return mape(ytr, oof).mean()


def hp_grid(name):
    en = [{'alpha': a, 'l1_ratio': l} for a in ALPHAS for l in L1S]
    if name == A2:
        return [{**g, 'w_exp': w} for g in en for w in W_EXP]
    if name == A3:
        return [{'l2sp': v} for v in (1e-3, 1e-2, 1e-1)]
    return en


def select_hp(name, ctx, Xtr, ytr, groups, extra=None):
    """Hyperparameters with the lowest inner-CV MAPE (``extra`` is passed unchanged)."""
    extra = extra or {}
    tab = pd.DataFrame([{**extra, **hp, 'cv': cv_mape(name, ctx, Xtr, ytr, groups, {**extra, **hp})}
                        for hp in hp_grid(name)]).sort_values('cv').reset_index(drop=True)
    return {k: tab.loc[0, k] for k in tab.columns if k != 'cv'}


# ---------------------------------------------------------------------------------------------------------------
# Physical consistency and timing
# ---------------------------------------------------------------------------------------------------------------
def physical_checks(pred, sim):
    """% of predicted parameter sets that are non-positive, have LII > m_PE (d_PE < d_NE), lie outside the fit
    bounds, or outside the simulation dataset."""
    pred = np.asarray(pred, float)
    mPE, mNE, LII = pred.T
    lo, hi = sim[TARGETS].min().to_numpy(), sim[TARGETS].max().to_numpy()
    return {'non-positive (%)': 100 * np.mean((pred <= 0).any(axis=1)),
            'LII > m_PE (%)': 100 * np.mean(LII > mPE + 1e-9),
            'outside fit bounds (%)': 100 * np.mean((mPE < 0.6) | (mPE > 1.1) | (mNE < 0.5) | (mNE > 1.1)),
            'outside simulation dataset (%)': 100 * np.mean(((pred < lo) | (pred > hi)).any(axis=1))}


def timeit(fn, repeat=5):
    """Median wall time (s) of fn()."""
    ts = []
    for _ in range(repeat):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return float(np.median(ts))
