"""Analyses of Sec. 9.4 and Appendix B, one function per result."""
import itertools
import pickle
import time

import numpy as np
import pandas as pd

from . import approaches as ap
from . import halfcell as hc
from .approaches import A2, A3, A4, A5, EO, FAST, HC_FIT, ORDER, SO
from .data import FEATURES, GROUPS, TARGETS
from .evaluation import (SPLITS, bootstrap, ci_table, cv_mape, inner_folds, mae, mape, physical_checks, point,
                         select_hp, split, timeit)


# ---------------------------------------------------------------------------------------------------------------
# Labels: half-cell fit
# ---------------------------------------------------------------------------------------------------------------
def refit_labels(real, curves, halfcell):
    """Re-run the half-cell fit of every cell; time per cell and difference from the stored labels."""
    q_max = np.max(halfcell[0])
    rows = []
    for _, r in real.iterrows():
        t = time.perf_counter()
        x = hc.fit(curves[r['cell_id']], halfcell)
        rows.append({'cell_id': r['cell_id'], 'fit time (s)': time.perf_counter() - t,
                     **{f'refit - label, {k}': v - r[k] for k, v in zip(TARGETS, [x[0], x[1], hc.lii(x, q_max)])}})
    return pd.DataFrame(rows).set_index('cell_id')


# ---------------------------------------------------------------------------------------------------------------
# 9.4.1-9.4.2: splits, uncertainty, leave-one-group-out, nested CV
# ---------------------------------------------------------------------------------------------------------------
def evaluate_split(ctx, real, name, B=5000, seed=0):
    """All approaches on one split (A3 pre-training set-up chosen with the training cells) with bootstrap CIs."""
    s = split(real, SPLITS[name])
    s.cfg = ap.select_tl_config(ctx, s.Xtr, s.ytr)
    s.pred = ap.run(ctx, s.Xtr, s.ytr, s.Xte, hp={A3: {'config': s.cfg}})
    s.bs, s.bs_mae = bootstrap(s.yte, s.pred, B, seed)
    s.ci, s.ci_mae = ci_table(s.bs, point(s.yte, s.pred)), ci_table(s.bs_mae, point(s.yte, s.pred, mae))
    return s


def training_resampling(ctx, s, B=300, seed=0):
    """Resample the training cells with replacement within their groups and retrain (all but A3)."""
    rng = np.random.default_rng(seed)
    g = s.tr['degradation_mode'].to_numpy()
    members = [np.flatnonzero(g == k) for k in pd.unique(g)]
    rows = []
    for b in range(B):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in members])
        for m, p in ap.run(ctx, s.Xtr[idx], s.ytr[idx], s.Xte, names=FAST).items():
            rows.append({'resample': b, 'model': m, 'Average': mape(s.yte, p).mean()})
    return pd.DataFrame(rows)


def leave_one_group_out(ctx, real, B=5000, seed=0):
    """Each group held out in turn. Returns the per-group average MAPE and the pooled MAPE over all 23 cells
    (with CIs from resampling whole groups)."""
    pred = {m: np.full((len(real), 3), np.nan) for m in ORDER}
    rows = []
    for g in GROUPS:
        s = split(real, [h for h in GROUPS if h != g])
        te = (real['degradation_mode'] == g).to_numpy()
        P = ap.run(ctx, s.Xtr, s.ytr, s.Xte, hp={A3: {'config': ap.select_tl_config(ctx, s.Xtr, s.ytr)}})
        for m, p in P.items():
            pred[m][te] = p
            rows.append({'held-out group': g, 'model': m, 'Average': mape(s.yte, p).mean()})
    table = pd.DataFrame(rows).pivot(index='held-out group', columns='model', values='Average').loc[GROUPS, ORDER]
    y = real[TARGETS].to_numpy()
    bs, _ = bootstrap(y, pred, B, seed, clusters=real['degradation_mode'])
    pooled = ci_table(bs, point(y, pred))
    return table, pooled[pooled.target == 'Average'].set_index('model').loc[ORDER], pred


def nested_cv(ctx, splits):
    """Test MAPE with default hyperparameters and with hyperparameters selected within the training cells."""
    rows = []
    for name, s in splits.items():
        groups = s.tr['degradation_mode'].to_numpy()
        best = {SO: select_hp(SO, ctx, s.Xtr, s.ytr, groups)}
        pex = {'p_alpha': best[SO]['alpha'], 'p_l1_ratio': best[SO]['l1_ratio']}   # predictor of A4/A5
        best.update({m: select_hp(m, ctx, s.Xtr, s.ytr, groups) for m in [EO, A2]})
        best.update({m: select_hp(m, ctx, s.Xtr, s.ytr, groups, extra=pex) for m in [A4, A5]})
        best[A3] = select_hp(A3, ctx, s.Xtr, s.ytr, groups, extra={'config': s.cfg})
        for m in ORDER:
            p = ap.APPROACHES[m](ctx, s.Xtr, s.ytr, s.Xte, **best[m])
            rows.append({'split': name, 'model': m, 'default': mape(s.yte, s.pred[m]).mean(),
                         'selected': mape(s.yte, p).mean(), 'hyperparameters': best[m]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# 9.4.3: data requirements (Figs. B.4, B.5) and transfer of the A4 correction (Fig. 27)
# ---------------------------------------------------------------------------------------------------------------
def weight_sweep(ctx, s, weights=(1, 2, 5, 10, 20, 50, 100, 275, 1000)):
    """A2 with weight w on each experimental cell: test MAPE and inner-CV MAPE (training cells only)."""
    g = s.tr['degradation_mode'].to_numpy()
    return pd.DataFrame([{'w': w, 'test cells': mape(s.yte, ap.data_augmentation(ctx, s.Xtr, s.ytr, s.Xte, w_exp=w)).mean(),
                          'inner CV': cv_mape(A2, ctx, s.Xtr, s.ytr, g, {'w_exp': w})} for w in weights])


def library_size(ctx, s, sizes=(25, 50, 100, 250, 500, 1000), n_rep=20, seed=0, names=(SO, A2, A4, A5)):
    """Random subsets of the simulation dataset (n_rep per size) plus the full dataset."""
    rng = np.random.default_rng(seed)
    n_all = len(ctx.df)
    rows = []
    for n in list(sizes) + [n_all]:
        for r in range(1 if n == n_all else n_rep):
            mask = np.zeros(n_all, bool)
            mask[rng.choice(n_all, n, replace=False) if n < n_all else np.arange(n_all)] = True
            for m, p in ap.run(ctx.subset(mask), s.Xtr, s.ytr, s.Xte, names=names).items():
                rows.append({'n_sim': n, 'repeat': r, 'model': m, 'Average': mape(s.yte, p).mean()})
    return pd.DataFrame(rows)


def cell_count(ctx, s, max_subsets=30, seed=0, names=(EO, A2, A4, A5)):
    """Random subsets of the training cells (at most max_subsets per size)."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(1, len(s.Xtr) + 1):
        combos = list(itertools.combinations(range(len(s.Xtr)), k))
        if len(combos) > max_subsets:
            combos = [combos[i] for i in rng.choice(len(combos), max_subsets, replace=False)]
        for c in combos:
            idx = np.array(c)
            for m, p in ap.run(ctx, s.Xtr[idx], s.ytr[idx], s.Xte, names=names).items():
                rows.append({'n_exp': k, 'model': m, 'Average': mape(s.yte, p).mean()})
    return pd.DataFrame(rows)


def tl_data_requirements(ctx, real, s, n_sub=20, sizes=(3, 6, 9, 12, 15, None), n_rep=3, seed=0):
    """EO, A2 and A3 vs. the number of experimental cells: (a) subsets of the training cells of ``s``,
    (b) cells drawn from the nine groups not held out (each group held out in turn; None = all their cells)."""
    names = [EO, A2, A3]
    rng = np.random.default_rng(seed)
    fixed = []
    for k in range(1, len(s.Xtr) + 1):
        combos = list(itertools.combinations(range(len(s.Xtr)), k))
        if len(combos) > n_sub:
            combos = [combos[i] for i in rng.choice(len(combos), n_sub, replace=False)]
        for c in combos:
            idx = np.array(c)
            for m, p in ap.run(ctx, s.Xtr[idx], s.ytr[idx], s.Xte, names=names).items():
                fixed.append({'n_exp': k, 'model': m, 'Average': mape(s.yte, p).mean()})
    rng = np.random.default_rng(seed)
    X, y, g = real[FEATURES].to_numpy(), real[TARGETS].to_numpy(), real['degradation_mode'].to_numpy()
    across = []
    for held in np.unique(g):
        te = g == held
        pool = np.flatnonzero(~te)
        for n in sizes:
            full = n is None or n >= len(pool)
            for r in range(1 if full else n_rep):
                idx = pool if full else rng.choice(pool, n, replace=False)
                for m, p in ap.run(ctx, X[idx], y[idx], X[te], names=names).items():
                    across.append({'held-out group': held, 'n_exp': 'all' if full else str(n), 'model': m,
                                   'Average': mape(y[te], p).mean()})
    # pre-trained network without fine-tuning: on the test cells of s, and median over the held-out groups
    P = ap.tl_source_pred(ctx, X)
    src = (mape(s.yte, ap.tl_source_pred(ctx, s.Xte)).mean(),
           float(np.median([mape(y[g == h], P[g == h]).mean() for h in np.unique(g)])))
    return pd.DataFrame(fixed), pd.DataFrame(across), src


def domain_gap(real, curves, halfcell):
    """Each cell simulated with its own fitted half-cell parameters vs. its measured curve (Fig. 26)."""
    rows, feats = {}, {}
    for _, r in real.iterrows():
        c = hc.compare_to_measurement(halfcell, (r['m_PE'], r['m_NE'], r['d_P'], r['d_N']), curves[r['cell_id']])
        feats[r['cell_id']] = c.pop('feat')
        rows[r['cell_id']] = c
    return pd.DataFrame(rows).T, feats


def delta_diagnosis(ctx, s):
    """Correction applied by A4 vs. the correction needed (label - predictor) on the test cells, and how well the
    correction is learned within the training cells (leave-one-cell-out R2)."""
    P = ctx.predictor()
    needed_tr, needed_te = s.ytr - P.predict(s.Xtr), s.yte - P.predict(s.Xte)
    applied_te = s.pred[A4] - s.pred[SO]
    applied_tr = ap.make_model().fit(s.Xtr, needed_tr).predict(s.Xtr)           # in-sample
    oof = np.array([ap.make_model().fit(np.delete(s.Xtr, i, 0), np.delete(needed_tr, i, 0)).predict(s.Xtr[[i]])[0]
                    for i in range(len(s.Xtr))])
    summary = pd.DataFrame({
        'LOCO R2 of the correction (training cells)': 1 - ((needed_tr - oof) ** 2).sum(0) / ((needed_tr - needed_tr.mean(0)) ** 2).sum(0),
        'r, applied vs. needed (test cells)': [np.corrcoef(applied_te[:, j], needed_te[:, j])[0, 1] for j in range(3)],
        'MAPE, Simulated data only (%)': mape(s.yte, s.pred[SO]), 'MAPE, Delta learning (A4) (%)': mape(s.yte, s.pred[A4]),
    }, index=TARGETS).T
    needed = pd.DataFrame(np.r_[needed_tr, needed_te], columns=TARGETS)
    needed['split'] = ['training'] * len(needed_tr) + ['test'] * len(needed_te)
    needed['group'] = np.r_[s.tr['degradation_mode'], s.te['degradation_mode']]
    by_group = needed.groupby(['split', 'group'], sort=False)[TARGETS].mean()
    return summary, by_group, (needed_tr, applied_tr, needed_te, applied_te)


def delta_gated(ctx, s):
    """A4 where each target's correction (none / constant / ElasticNet) is chosen by inner CV."""
    P = ctx.predictor()
    res = s.ytr - P.predict(s.Xtr)
    err = {k: np.zeros(3) for k in ['none', 'bias', 'full']}
    for tr, va in inner_folds(s.tr['degradation_mode'].to_numpy()):
        full = ap.make_model().fit(s.Xtr[tr], res[tr]).predict(s.Xtr[va])
        err['none'] += np.abs(res[va]).sum(0)
        err['bias'] += np.abs(res[va] - res[tr].mean(0)).sum(0)
        err['full'] += np.abs(res[va] - full).sum(0)
    corr = {'none': np.zeros((len(s.Xte), 3)), 'bias': np.tile(res.mean(0), (len(s.Xte), 1)),
            'full': ap.make_model().fit(s.Xtr, res).predict(s.Xte)}
    choice = [min(err, key=lambda k: err[k][j]) for j in range(3)]
    return P.predict(s.Xte) + np.column_stack([corr[c][:, j] for j, c in enumerate(choice)]), choice


# ---------------------------------------------------------------------------------------------------------------
# 9.4.4 and Appendix B: sensitivity (Table B.2), half-cell baseline and cost (Table B.3), consistency, curves
# ---------------------------------------------------------------------------------------------------------------
def coverage_sensitivity(ctx, s):
    """Table B.2(a): parts of the simulation dataset removed."""
    sim, lo = ctx.df, s.ytr.min(0)
    masks = {'Full dataset': np.ones(len(sim), bool),
             'm_PE >= 0.75 only': (sim['m_PE'] >= 0.75 - 1e-9).to_numpy(),
             'm_NE >= 0.70 only': (sim['m_NE'] >= 0.70 - 1e-9).to_numpy(),
             'Training-cell range only': ((sim['m_PE'] >= lo[0] - 1e-9) & (sim['m_NE'] >= lo[1] - 1e-9)
                                          & (sim['LII'] >= lo[2])).to_numpy()}
    rows = {}
    for name, mask in masks.items():
        c = ctx.subset(mask)
        out = ((s.yte < c.y.min(0)) | (s.yte > c.y.max(0))).any(1).sum()
        rows[f'{name} ({out})'] = {m: mape(s.yte, p).mean() for m, p in ap.run(c, s.Xtr, s.ytr, s.Xte, names=FAST).items()}
    return pd.DataFrame(rows).T.rename_axis('simulation dataset (test cells outside)')


FIDELITY = {'Reference': None, 'Graphite of another cell': dict(ne=('NE', 1)),
            'Graphite curve at C/30': dict(ne=('NE_C30', 1)),
            'OCV offset -20 mV': dict(v_offset=-0.020), 'OCV offset -10 mV': dict(v_offset=-0.010),
            'OCV offset +10 mV': dict(v_offset=0.010), 'OCV offset +20 mV': dict(v_offset=0.020),
            'PE capacity -5%': dict(pe_cap_scale=0.95), 'PE capacity +5%': dict(pe_cap_scale=1.05)}


def fidelity_sensitivity(sim, hc_curves, s):
    """Table B.2(b): the simulation dataset regenerated with a perturbed half-cell model (hc_curves: the half-cell
    reference curves, hc.halfcell_curves())."""
    rows = {}
    for name, kw in FIDELITY.items():
        lib = sim if kw is None else hc.simulate_library(hc.halfcell_model(hc_curves, **kw))
        P = ap.run(ap.SimContext(lib), s.Xtr, s.ytr, s.Xte, names=FAST)
        rows[name] = {m: mape(s.yte, p).mean() for m, p in P.items()}
    return pd.DataFrame(rows).T.rename_axis('half-cell model')


def label_noise(ctx, s, levels=(0, 2.5, 5, 10), n_rep=30, seed=0):
    """Table B.2(c): multiplicative Gaussian noise (% sd) on the training labels, mean over n_rep repetitions."""
    rng = np.random.default_rng(seed)
    rows = []
    for lvl in levels:
        for r in range(1 if lvl == 0 else n_rep):
            y_noisy = s.ytr * (1 + lvl / 100 * rng.standard_normal(s.ytr.shape))
            rows += [{'noise (%)': lvl, 'model': m, 'Average': mape(s.yte, p).mean()}
                     for m, p in ap.run(ctx, s.Xtr, y_noisy, s.Xte, names=FAST).items()]
    tab = pd.DataFrame(rows).groupby(['noise (%)', 'model'])['Average'].mean().unstack()[FAST]
    return tab.rename(index=lambda v: 'None' if v == 0 else f'{v:g}%')


def computational_cost(sim, s, t_library, t_fit, config='noise1.0'):
    """Table B.3 (cost part): each approach trained from scratch; one-time cost = simulations (if used) + labeling
    the training cells by the half-cell fit + training."""
    rows = {}
    for m in ORDER:
        c = ap.SimContext(sim)
        t0 = time.perf_counter()
        if m == EO:
            mdl = ap.make_model().fit(s.Xtr, s.ytr); f = mdl.predict; objs = [mdl]
        elif m == SO:
            mdl = ap.make_model().fit(c.X, c.y); f = mdl.predict; objs = [mdl]
        elif m == A2:
            mdl = ap.make_model().fit(np.vstack([c.X, s.Xtr]), np.vstack([c.y, s.ytr])); f = mdl.predict; objs = [mdl]
        elif m == A3:
            srcs = [c.tl_source(k, config) for k in c.tl_seeds]
            nets = [k.finetune(s.Xtr, s.ytr) for k in srcs]
            f = lambda X: np.mean([k.predict(X, n) for k, n in zip(srcs, nets)], axis=0); objs = nets
        elif m == A4:
            p = ap.make_model().fit(c.X, c.y); cr = ap.make_model().fit(s.Xtr, s.ytr - p.predict(s.Xtr))
            f = lambda X: p.predict(X) + cr.predict(X); objs = [p, cr]
        else:
            p = ap.make_model().fit(c.X, c.y); cr = ap.make_model().fit(np.hstack([s.Xtr, p.predict(s.Xtr)]), s.ytr)
            f = lambda X: cr.predict(np.hstack([X, p.predict(X)])); objs = [p, cr]
        t_train = time.perf_counter() - t0
        t_cell = timeit(lambda: f(s.Xte), repeat=3 if m == A3 else 50) / len(s.Xte)
        rows[m] = {'time per cell (ms)': 1000 * t_cell,
                   'one-time cost (s)': (t_library if m != EO else 0) + (len(s.Xtr) * t_fit if m != SO else 0) + t_train,
                   'model size (kB)': len(pickle.dumps(objs)) / 1024}
    rows[HC_FIT] = {'time per cell (ms)': 1000 * t_fit, 'one-time cost (s)': np.nan, 'model size (kB)': np.nan}
    return pd.DataFrame(rows).T


def feasible_parameterization(sim, splits):
    """Predict logit(LII / m_PE) instead of LII, so that LII < m_PE by construction; average MAPE over the splits."""
    def to_z(y):
        r = np.clip(y[:, 2] / y[:, 0], 1e-3, 1 - 1e-4)
        return np.c_[y[:, 0], y[:, 1], np.log(r / (1 - r))]

    def from_z(z):
        return np.c_[z[:, 0], z[:, 1], z[:, 0] / (1 + np.exp(-z[:, 2]))]

    sim_z = sim.copy()
    sim_z[TARGETS] = to_z(sim[TARGETS].to_numpy())
    ctx_z = ap.SimContext(sim_z)
    rows = []
    for name, s in splits.items():
        for m in FAST:
            pz = from_z(ap.APPROACHES[m](ctx_z, s.Xtr, to_z(s.ytr), s.Xte))
            rows.append({'split': name, 'model': m, 'direct LII': mape(s.yte, s.pred[m]).mean(),
                         'logistic LII / m_PE': mape(s.yte, pz).mean(),
                         'LII > m_PE (%), direct': physical_checks(s.pred[m], sim)['LII > m_PE (%)'],
                         'LII > m_PE (%), logistic': physical_checks(pz, sim)['LII > m_PE (%)']})
    return pd.DataFrame(rows).groupby('model')[['direct LII', 'logistic LII / m_PE', 'LII > m_PE (%), direct',
                                                'LII > m_PE (%), logistic']].mean().loc[FAST]


def parameter_uncertainty(real, curves, halfcell):
    """Local uncertainty of the fitted half-cell parameters (Appendix B.2)."""
    rows, corrs = [], []
    for _, r in real.iterrows():
        theta = (r['m_PE'], r['m_NE'], r['d_P'], r['d_N'])
        u = hc.local_uncertainty(curves[r['cell_id']], theta, halfcell)
        corrs.append(u.pop('corr'))
        rows.append({'cell_id': r['cell_id'], 'rel. sd m_PE (%)': 100 * u['sd m_PE'] / r['m_PE'],
                     'rel. sd m_NE (%)': 100 * u['sd m_NE'] / r['m_NE'], 'rel. sd LII (%)': 100 * u['sd LII'] / r['LII']})
    names = ['m_PE', 'm_NE', 'd_P', 'd_N']
    return pd.DataFrame(rows).set_index('cell_id'), pd.DataFrame(np.mean(corrs, axis=0), index=names, columns=names)


def reconstruction(halfcell, preds, te, curves):
    """Charge curves rebuilt from predicted parameters (Fig. B.3): absolute capacity error, V-Q and dQ/dV errors per
    cell, and dQ/dV features."""
    rows, feats = [], {}
    for m, P in preds.items():
        for p, cid in zip(P, te['cell_id']):
            r = hc.reconstruct(p, halfcell, curves[cid])
            feats[(m, cid)] = r.pop('feat')
            r['capacity error (%)'] = abs(r['capacity error (%)'])
            rows.append({'model': m, 'cell_id': cid, **r})
    return pd.DataFrame(rows), feats
