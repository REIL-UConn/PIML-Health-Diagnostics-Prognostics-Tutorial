"""Figure style of the manuscript and one function per figure (saved to results/<name>.pdf)."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .approaches import A2, A3, A4, A5, EO, HC_FIT, ORDER, SO
from .data import FEATURES, GROUPS, TARGETS, V_GRID

OUT = Path(__file__).resolve().parents[1] / 'results'

PALETTE = {SO: '#dedede', EO: '#a3a3a3', A4: '#eb9794', A2: '#fcd5ae', A5: '#d7b8e0', A3: '#b5dcc2', HC_FIT: '#595959'}
EDGE = {SO: '#8a8a8a', EO: '#4f4f4f', A4: '#b60329', A2: '#d9822b', A5: '#7b3f8f', A3: '#2f7a4c', HC_FIT: '#262626'}
MARKER = {SO: 'o', EO: 's', A4: 'D', A2: '^', A5: 'P', A3: 'v', HC_FIT: 'X'}
SHORT = {EO: 'Exp. only', SO: 'Sim. only', A2: 'Data aug. (A2)', A3: 'Transfer (A3)', A4: 'Delta (A4)', A5: 'Delta (A5)'}
TRAIN, TEST = ('#999dcb', '#5a5e9e'), ('#fcd5ae', '#d9822b')          # (fill, edge) of training and test cells
TEX = {'m_PE': r'$m_\mathrm{PE}$', 'm_NE': r'$m_\mathrm{NE}$', 'LII': r'$LII$', 'Average': 'Average'}
GROUP_TEX = {'Fresh': 'Fresh', 'LLI-1': 'LLI-1', 'LLI-2': 'LLI-2', 'LAM_NE-1': r'LAM$_\mathrm{NE}$-1',
             'LAM_PE_LLI-1': r'LAM$_\mathrm{PE,LLI}$-1', 'LAM_PE_LLI-2': r'LAM$_\mathrm{PE,LLI}$-2',
             'LAM_NE_LLI-1': r'LAM$_\mathrm{NE,LLI}$-1', 'LAM_NE_LLI-2': r'LAM$_\mathrm{NE,LLI}$-2',
             'All_mode-1': 'All mode-1', 'All_mode-2': 'All mode-2'}

W, FS, FST, INK = 6.5, 11.5, 11, '#262626'                         # text width (in), label/tick sizes (pt)
RC = {'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
      'font.size': FS, 'axes.labelsize': FS, 'xtick.labelsize': FST, 'ytick.labelsize': FST, 'legend.fontsize': FST - 1,
      'axes.linewidth': 0.7, 'xtick.major.width': 0.7, 'ytick.major.width': 0.7, 'xtick.major.size': 3,
      'ytick.major.size': 3, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False,
      'savefig.dpi': 300, 'savefig.bbox': 'tight', 'axes.labelpad': 3, 'figure.dpi': 110, 'axes.edgecolor': INK,
      'xtick.color': INK, 'ytick.color': INK, 'text.color': INK, 'axes.labelcolor': INK, 'axes.titlesize': FS,
      'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'axes.titlepad': 5, 'lines.linewidth': 1.4,
      'lines.markersize': 4, 'legend.handletextpad': 0.5, 'legend.columnspacing': 1.2}


def style():
    mpl.rcdefaults()
    mpl.rcParams.update(RC)


def fs(height, frac=1.0):
    """Figure size: ``frac`` of the text width; ``height`` is given for a 12-in wide layout."""
    return (W * frac, height * W / 12)


def table(df, name, digits=2):
    """Save a table to results/<name>.csv and return it rounded for display."""
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / f'{name}.csv')
    return df.round(digits)


def fmt_ci(ci, digits=1):
    """'point [low–high]' per approach (rows) and target (columns) from an evaluation.ci_table."""
    v = ci.apply(lambda r: f'{r.point:.{digits}f} [{r.ci_low:.{digits}f}–{r.ci_high:.{digits}f}]', axis=1)
    tab = ci.assign(v=v).pivot(index='model', columns='target', values='v')
    return tab.loc[[m for m in ORDER + [HC_FIT] if m in tab.index], [t for t in TARGETS + ['Average'] if t in tab.columns]]


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f'{name}.pdf', bbox_inches=fig.bbox_inches if getattr(fig, 'fixed_canvas', False) else 'tight')


def top_legend(fig, handles, labels, ncol, pad=0.01, **kw):
    """Shared legend centred above the panels (call after tight_layout)."""
    fig.canvas.draw()
    to_fig = fig.transFigure.inverted()
    boxes = [ax.get_tightbbox(fig.canvas.get_renderer()).transformed(to_fig) for ax in fig.axes]
    x_mid = (min(b.x0 for b in boxes) + max(b.x1 for b in boxes)) / 2
    return fig.legend(handles, labels, loc='lower center', ncol=ncol, bbox_to_anchor=(x_mid, max(b.y1 for b in boxes) + pad),
                      frameon=False, **kw)


def _heatmap(ax, table, annot=None, vmin=None, vmax=None, cbar=True, fontsize=9.5):
    """Annotated heatmap (rows = conditions, columns = approaches); the lowest value of each row is boxed in bold."""
    annot = table.map(lambda v: f'{v:.1f}') if annot is None else annot
    sns.heatmap(table, annot=annot, fmt='', cmap='Blues', vmin=vmin, vmax=vmax, cbar=cbar,
                cbar_kws={'label': 'Average MAPE (%)'} if cbar else None, linewidths=1.2, linecolor='white', ax=ax,
                annot_kws={'fontsize': fontsize})
    best = np.nanargmin(table.to_numpy(float), axis=1)
    for k, txt in enumerate(ax.texts):                               # seaborn writes the labels row by row
        i, j = divmod(k, table.shape[1])
        if j == best[i]:
            txt.set_weight('bold')
    for i, j in enumerate(best):
        ax.add_patch(Rectangle((j + 0.09, i + 0.09), 0.82, 0.82, fill=False, edgecolor='#1a1a1a', lw=1.2, zorder=5))
    ax.set_xticklabels([SHORT.get(c, c).replace(' (', '\n(') for c in table.columns], rotation=0)
    ax.tick_params(axis='both', length=0)
    ax.set_xlabel(''); ax.set_ylabel('')


def _boxes(ax, df, xcol, levels, models, width=0.84, whis=1.5, lw=0.8):
    """Grouped box plots of 'Average' over random subsets (median, IQR, whiskers 1.5 IQR, no outliers).
    Returns the highest whisker end."""
    n = len(models); w = width / n; top = 0.0
    for j, m in enumerate(models):
        g = df[df.model == m].groupby(xcol)['Average']
        data = [g.get_group(l).values if l in g.groups else np.array([np.nan]) for l in levels]
        bp = ax.boxplot(data, positions=np.arange(len(levels)) - width / 2 + w * (j + 0.5), widths=w * 0.82,
                        patch_artist=True, showfliers=False, whis=whis, manage_ticks=False, zorder=2,
                        boxprops={'lw': lw}, whiskerprops={'lw': lw, 'color': EDGE[m]},
                        capprops={'lw': lw, 'color': EDGE[m]}, medianprops={'lw': 1.1, 'color': '#333333'})
        for patch in bp['boxes']:
            patch.set_facecolor(PALETTE[m]); patch.set_edgecolor(EDGE[m])
        top = max([top] + [np.nanmax(wl.get_ydata()) for wl in bp['whiskers']])
    for k in range(len(levels) - 1):
        ax.axvline(k + 0.5, color='#CCCCCC', lw=0.6, zorder=1)
    ax.set_xticks(range(len(levels))); ax.set_xticklabels([str(l) for l in levels])
    ax.set_xlim(-0.6, len(levels) - 0.4)
    ax.tick_params(axis='x', length=0)
    return top


def _ylim(ax, top, cap=100):
    hi = min(cap, 20 * np.ceil(top / 20))
    ax.set_ylim(0, hi); ax.set_yticks(np.arange(0, hi + 1, 10 if hi <= 40 else 20))


def _bars(ax, ci, metric_targets):
    """Grouped bars with 95% CI, one group per target and one bar per approach."""
    w = 0.84 / len(ORDER)
    for k, m in enumerate(ORDER):
        sub = ci[ci.model == m].set_index('target').loc[metric_targets]
        x = np.arange(len(metric_targets)) - 0.42 + w * (k + 0.5)
        ax.bar(x, sub.point, width=w * 0.9, color=PALETTE[m], edgecolor=EDGE[m], lw=0.78, label=m)
        ax.errorbar(x, sub.point, yerr=[sub.point - sub.ci_low, sub.ci_high - sub.point], fmt='none',
                    ecolor='#333333', capsize=1.8, lw=0.72)
    ax.set_xticks(range(len(metric_targets))); ax.set_xticklabels([TEX[t] for t in metric_targets])


# ---------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------
def fig23(ci):
    """Average and per-target MAPE on S1 with 95% bootstrap CIs."""
    avg = ci[ci.target == 'Average'].set_index('model').loc[ORDER]
    fig, axes = plt.subplots(1, 2, figsize=fs(6), gridspec_kw={'width_ratios': [1, 1.55]})
    ax = axes[0]
    for i, m in enumerate(ORDER[::-1]):
        r = avg.loc[m]
        ax.barh(i, r.point, color=PALETTE[m], edgecolor=EDGE[m], lw=0.78, height=0.7)
        ax.errorbar(r.point, i, xerr=[[r.point - r.ci_low], [r.ci_high - r.point]], color='#333333', capsize=2.4, lw=0.85)
        ax.text(r.ci_high + 0.8, i, f'{r.point:.1f}', va='center', fontsize=10.5, color='#3F3F46', weight='bold')
    ax.set_yticks(range(len(ORDER))); ax.set_yticklabels(ORDER[::-1])
    ax.set_xlabel('Average MAPE (%)'); ax.set_title('(a)')
    ax.set_xlim(0, avg.ci_high.max() * 1.22)
    _bars(axes[1], ci, TARGETS)
    axes[1].set_ylabel('MAPE (%)'); axes[1].set_title('(b)')
    h, l = axes[1].get_legend_handles_labels()
    plt.tight_layout(); top_legend(fig, h, l, ncol=3)
    return fig


def fig24(yte, pred, sim):
    """Predicted vs. true values on the S1 test cells; dashed box: range of the simulation dataset."""
    show = [EO, SO, A2, A4]
    fig, axes = plt.subplots(1, 3, figsize=fs(4.9))
    for j, t in enumerate(TARGETS):
        ax = axes[j]
        lo, hi = sim[t].min(), sim[t].max()
        allv = np.r_[yte[:, j], np.concatenate([pred[m][:, j] for m in show])]
        pad = 0.06 * (allv.max() - allv.min()); a, b = allv.min() - pad, allv.max() + pad
        ax.add_patch(Rectangle((lo, lo), hi - lo, hi - lo, facecolor='#f5f5f5', edgecolor='#a6a6a6', ls='--', lw=0.78,
                               zorder=0, label='Simulation domain'))
        ax.plot([a, b], [a, b], 'k--', lw=0.78, zorder=1)
        for m in show:
            ax.scatter(yte[:, j], pred[m][:, j], s=28.5, marker=MARKER[m], facecolor=PALETTE[m], edgecolor=EDGE[m],
                       lw=0.78, zorder=2 if m in (EO, SO) else 3, label=m)
        ax.set_xlim(a, b); ax.set_ylim(a, b); ax.set_aspect('equal')
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4)); ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
        ax.set_xlabel(f'True {TEX[t]}'); ax.set_ylabel(f'Predicted {TEX[t]}'); ax.set_title(f'({"abc"[j]})')
    h, l = axes[0].get_legend_handles_labels()
    plt.tight_layout(); top_legend(fig, h, l, ncol=3)
    return fig


def fig25(splits):
    """Average MAPE with 95% CI of each approach on the six splits; the best approach per split is boxed."""
    names = list(splits)
    get = lambda s, m, c: splits[s].ci.set_index(['model', 'target']).loc[(m, 'Average'), c]
    M, LO, HI = (np.array([[get(s, m, c) for m in ORDER] for s in names]) for c in ('point', 'ci_low', 'ci_high'))
    fig = plt.figure(figsize=(W, 4.6))
    ax, cax = fig.add_axes([0.45 / W, 0.08 / 4.6, 5.3 / W, 4.05 / 4.6]), fig.add_axes([5.9 / W, 0.08 / 4.6, 0.13 / W, 4.05 / 4.6])
    im = ax.imshow(M, cmap='Blues', vmin=5, vmax=50, aspect='auto')
    for i in range(len(names)):
        b = int(np.argmin(M[i]))
        for j in range(len(ORDER)):
            ax.text(j, i, f'{M[i, j]:.1f}\n[{LO[i, j]:.0f}–{HI[i, j]:.0f}]', ha='center', va='center', fontsize=FST,
                    color='white' if M[i, j] > 30 else INK, fontweight='bold' if j == b else 'normal', linespacing=1.1)
        ax.add_patch(Rectangle((b - 0.46, i - 0.44), 0.92, 0.88, fill=False, ec=INK, lw=1.4))
    ax.xaxis.tick_top()
    ax.set_xticks(range(len(ORDER))); ax.set_xticklabels(['Exp. only', 'Sim. only', 'A2', 'A3', 'A4', 'A5'], fontsize=FS)
    ax.tick_params(axis='x', pad=9)
    for j, m in enumerate(ORDER):                                     # colour key above each column
        ax.add_patch(Rectangle((j - 0.46, -0.6), 0.92, 0.08, color=EDGE[m], clip_on=False))
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=FS)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(ORDER)), minor=True); ax.set_yticks(np.arange(-0.5, len(names)), minor=True)
    ax.grid(which='minor', color='white', lw=2); ax.tick_params(which='minor', length=0)
    cb = fig.colorbar(im, cax=cax); cb.set_label('Average MAPE (%)'); cb.outline.set_visible(False)
    fig.fixed_canvas = True                                           # saved at its printed size, not cropped
    return fig


def fig26(sim, real, train, sim_of_cell, cells=('LAM_NE-1#1', 'All_mode-2#0')):
    """Simulation-reality gap: (a) measured and simulated dQ/dV of two cells, (b) RMS difference, (c) PCA."""
    S, E = sim[FEATURES].to_numpy(), real[FEATURES].to_numpy()
    Z = StandardScaler().fit(S)
    pca = PCA(2).fit(Z.transform(S))
    Ps, Pe = pca.transform(Z.transform(S)), pca.transform(Z.transform(E))
    fig, axes = plt.subplots(1, 3, figsize=fs(4.9))
    ax = axes[0]
    for cid, col in zip(cells, (TRAIN[1], TEST[1])):
        i = int(np.flatnonzero(real['cell_id'] == cid)[0])
        ax.plot(V_GRID, E[i], color=col, lw=1.3)
        ax.plot(V_GRID, sim_of_cell[cid], color=col, lw=1.04, ls='--')
    ax.set_xlabel('Voltage (V)'); ax.set_ylabel('dQ/dV (mAh/V)'); ax.set_title('(a)')
    ax = axes[1]
    D = np.array([E[i] - sim_of_cell[c] for i, c in enumerate(real['cell_id'])])
    for mask, col in [(train, TRAIN[1]), (~train, TEST[1])]:
        ax.plot(V_GRID, np.sqrt((D[mask] ** 2).mean(axis=0)), color=col, lw=1.3)
    ax.set_ylim(bottom=0)
    ax.set_xlabel('Voltage (V)'); ax.set_ylabel('RMS difference (mAh/V)'); ax.set_title('(b)')
    ax = axes[2]
    ax.scatter(Ps[:, 0], Ps[:, 1], s=2.4, color='#c9c9c9', rasterized=True)
    ax.scatter(Pe[train, 0], Pe[train, 1], s=24, marker='o', facecolor=TRAIN[0], edgecolor=TRAIN[1], lw=0.78)
    ax.scatter(Pe[~train, 0], Pe[~train, 1], s=24, marker='^', facecolor=TEST[0], edgecolor=TEST[1], lw=0.78)
    ax.set_xlabel(f'PC1 ({100 * pca.explained_variance_ratio_[0]:.0f}%)')
    ax.set_ylabel(f'PC2 ({100 * pca.explained_variance_ratio_[1]:.0f}%)'); ax.set_title('(c)')
    h = [Line2D([], [], color='#555555', lw=1.3, label='Experimental'),
         Line2D([], [], color='#555555', lw=1.04, ls='--', label='Simulated'),
         Line2D([], [], color=TRAIN[1], lw=1.3, marker='o', ms=5, mfc=TRAIN[0], mec=TRAIN[1], label=f'Training cells ({train.sum()})'),
         Line2D([], [], color=TEST[1], lw=1.3, marker='^', ms=5, mfc=TEST[0], mec=TEST[1], label=f'Test cells ({(~train).sum()})'),
         Line2D([], [], ls='', marker='o', ms=3, color='#c9c9c9', label=f'Simulation dataset ({len(sim):,})')]
    plt.tight_layout(); top_legend(fig, h, [x.get_label() for x in h], ncol=5, handlelength=2.2)
    return fig


def fig27(needed_tr, applied_tr, needed_te, applied_te, r):
    """Correction applied by A4 vs. the correction needed, per target; r = correlation on the test cells."""
    fig, axes = plt.subplots(1, 3, figsize=fs(4.9))
    for j, t in enumerate(TARGETS):
        ax = axes[j]
        v = np.r_[needed_tr[:, j], needed_te[:, j], applied_te[:, j], applied_tr[:, j]]
        pad = 0.08 * (v.max() - v.min()); lo, hi = v.min() - pad, v.max() + pad
        ax.plot([lo, hi], [lo, hi], 'k--', lw=0.78)
        ax.scatter(needed_tr[:, j], applied_tr[:, j], s=22.5, marker='o', facecolor=TRAIN[0], edgecolor=TRAIN[1], lw=0.78,
                   label='Training cells (in-sample)')
        ax.scatter(needed_te[:, j], applied_te[:, j], s=25.5, marker='^', facecolor=TEST[0], edgecolor=TEST[1], lw=0.78,
                   label='Test cells')
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
        step = 0.2 if hi - lo > 0.5 else 0.1
        ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(step)); ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(step))
        ax.set_xlabel('Needed correction (-)'); ax.set_title(f'({"abc"[j]}) {TEX[t]}')
        ax.text(0.04, 0.96, f'$r$ = {r[t]:.2f}', transform=ax.transAxes, ha='left', va='top')
    axes[0].set_ylabel('Applied correction (-)')
    h, l = axes[0].get_legend_handles_labels()
    plt.tight_layout(); top_legend(fig, h, l, ncol=2)
    return fig


def figB1(ci_mae):
    """MAE on S1 with 95% bootstrap CIs."""
    fig, ax = plt.subplots(figsize=fs(5.2))
    _bars(ax, ci_mae, TARGETS + ['Average'])
    ax.set_ylabel('MAE (normalized capacity)')
    h, l = ax.get_legend_handles_labels()
    plt.tight_layout(); top_legend(fig, h, l, ncol=3)
    return fig


def figB2(table, pooled):
    """Average MAPE per held-out group and pooled over all 23 cells."""
    tab = table.copy()
    tab.loc['All 23 cells'] = pooled['point']
    fig, ax = plt.subplots(figsize=fs(8.4))
    _heatmap(ax, tab, fontsize=10.5)
    ax.set_yticklabels([GROUP_TEX[g] for g in GROUPS] + ['All 23 cells'], rotation=0)
    ax.axhline(len(GROUPS), color='white', lw=3.9)
    plt.tight_layout()
    return fig


def figB3(curves, feats, cells=('LLI-2#0', 'LAM_PE_LLI-2#1', 'All_mode-1#0')):
    """Measured dQ/dV of three test cells and the curves rebuilt from the half-cell fit and from predictions."""
    fig, axes = plt.subplots(1, 3, figsize=fs(4.6))
    for j, (ax, cid) in enumerate(zip(axes, cells)):
        ax.plot(V_GRID, curves[cid]['feat'], color='black', lw=1.56, label='Experimental')
        ax.plot(V_GRID, feats[(HC_FIT, cid)], color='#262626', lw=1.17, ls=':', label='Half-cell fit (labels)')
        for m in [EO, A2, A4]:
            ax.plot(V_GRID, feats[(m, cid)], color=EDGE[m], lw=1.17, ls='--', label=m)
        ax.set_xlim(3.15, 3.55); ax.set_xticks([3.2, 3.3, 3.4, 3.5])
        ax.set_xlabel('Voltage (V)'); ax.set_title(f'({"abc"[j]})')
        ax.set_ylim(top=ax.get_ylim()[1] * 1.2)
        ax.text(0.97, 0.97, GROUP_TEX[cid.split('#')[0]], transform=ax.transAxes, ha='right', va='top')
    axes[0].set_ylabel('dQ/dV (mAh/V)')
    h, l = axes[0].get_legend_handles_labels()
    plt.tight_layout(); top_legend(fig, h, l, ncol=3)
    return fig


def figB4(weights, nsim, ncell, eo_level, so_level):
    """S1 vs. (a) weight of the experimental cells in A2, (b) number of simulations, (c) number of training cells."""
    fig = plt.figure(figsize=fs(9.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.42, 0.58], height_ratios=[1, 1])
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    ax = axes[0]
    ax.plot(weights['w'], weights['test cells'], marker=MARKER[A2], ms=4, color=EDGE[A2], mfc=PALETTE[A2], lw=1.3, label='Test cells')
    ax.plot(weights['w'], weights['inner CV'], marker='o', ms=3.5, ls='--', lw=1.3, color='#555555', mfc='white',
            label='Inner CV (training cells)')
    ax.set_xscale('log'); ax.set_xticks([1, 10, 100, 1000]); ax.set_xticklabels(['1', '10', '100', '1000'])
    ax.set_xlabel('Weight $w$ of each experimental cell'); ax.set_ylabel('Average MAPE (%)')
    ax.set_ylim(0, 28); ax.set_title('(a)')
    ax.legend(frameon=False, fontsize=8.5, loc='lower left', handlelength=1.6, borderaxespad=0.3)
    ax = axes[1]
    top = _boxes(ax, nsim, 'n_sim', [25, 100, 250, 1000, 2475], [SO, A2, A4, A5])
    ax.axhline(eo_level, color=EDGE[EO], ls=':', lw=1.43, zorder=4)
    ax.set_xlabel('Number of simulations'); ax.set_ylabel('Average MAPE (%)'); _ylim(ax, top); ax.set_title('(b)')
    ax = axes[2]
    top = _boxes(ax, ncell, 'n_exp', list(range(1, 10)), [EO, A2, A4, A5])
    ax.axhline(so_level, color=EDGE[SO], ls=':', lw=1.43, zorder=4)
    ax.set_xlabel('Number of experimental training cells'); ax.set_ylabel('Average MAPE (%)'); _ylim(ax, top); ax.set_title('(c)')
    methods = [EO, SO, A2, A4, A5]
    h = [Patch(facecolor=PALETTE[m], edgecolor=EDGE[m], lw=0.8) for m in methods]
    plt.tight_layout(); top_legend(fig, h, methods, ncol=3, handlelength=1.4, handleheight=0.9)
    return fig


def figB5(fixed, across, src, caps=(100, 120)):
    """EO, A2, A3 vs. the number of experimental cells: (a) subsets of the S1 training cells, (b) cells drawn from
    the nine groups not held out. Dotted: the pre-trained network without fine-tuning."""
    models = [EO, A2, A3]
    fig = plt.figure(figsize=(W, 5.7))
    axs = [fig.add_axes([0.62 / W, 3.1 / 5.7, 5.7 / W, 1.8 / 5.7]), fig.add_axes([0.62 / W, 0.55 / 5.7, 5.7 / W, 1.8 / 5.7])]
    lev_a, lev_b = list(range(1, 10)), ['3', '6', '9', '12', '15', 'all']
    w_b = 0.72 * (len(lev_b) + 0.2) / (len(lev_a) + 0.2)              # same printed box width in (a) and (b)
    tops = [_boxes(axs[0], fixed, 'n_exp', lev_a, models, width=0.72), _boxes(axs[1], across, 'n_exp', lev_b, models, width=w_b)]
    for ax, level, top, cap in zip(axs, src, tops, caps):
        ax.axhline(level, color=EDGE[A3], ls=':', lw=1.2, zorder=4)
        _ylim(ax, top, cap=cap)
        ax.set_ylabel('Average MAPE (%)')
    axs[0].set_xlabel('Number of experimental cells (subsets of the 9 training cells of S1)')
    axs[1].set_xlabel('Number of experimental cells (drawn from the 9 groups not held out)')
    axs[0].set_title('(a)'); axs[1].set_title('(b)')
    h = [Patch(facecolor=PALETTE[m], edgecolor=EDGE[m], lw=0.8, label=m) for m in models]
    h.append(Line2D([], [], color=EDGE[A3], lw=1.2, ls=':', label='Pre-trained network, no fine-tuning'))
    fig.legend(handles=h, ncol=2, loc='upper center', bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=FST - 1,
               columnspacing=1.5, handlelength=1.4, handleheight=0.9, borderaxespad=0.1)
    return fig
