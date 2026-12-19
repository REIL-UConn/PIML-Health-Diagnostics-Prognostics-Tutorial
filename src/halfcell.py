"""Half-cell model: reference curves, forward simulation, simulation dataset, and the fit that gives the labels.

Half-cell parameters x = (m_PE, m_NE, d_PE, d_NE): active-material scaling of each electrode and the two
slippages (mAh). LII = m_PE - (d_PE - d_NE) / q_PE,max.
"""
import itertools

import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import ElementwiseProblem
from pymoo.optimize import minimize
from scipy.interpolate import PchipInterpolator, interp1d
from scipy.signal import find_peaks

from .data import FEATURES, TARGETS, read_sheet, to_features

# Half-cell curves in the raw file: sheet, electrode mass (mg; 12-mm disks) and capacity normalization factor
_AREA = 0.25 * np.pi * 1.2 ** 2
HALF_CELLS = {'PE': ('12-LFP C_20 Updated', 13.5 * _AREA, 20.16),          # LFP, 13.5 mg/cm2
              'NE': ('12-Graphite Half-cell @ C_20', 5.77 * _AREA, 11.4),   # graphite, 5.77 mg/cm2
              'NE_C30': ('12-Graphite Half-cell @ C_30', 5.77 * _AREA, 11.4)}
REFERENCE = {'PE': ('PE', 1), 'NE': ('NE', 2)}                  # (curve, replicate) used in the paper

BOUNDS = np.array([[0.6, 0.5, 0.005, 0.0], [1.1, 1.1, 0.5, 1.0]])   # fit bounds of (m_PE, m_NE, d_PE, d_NE)

# Simulation grid (Sec. 9.1.2): d_PE = d_NE + delta, so d_PE >= d_NE
M_PE_GRID = np.round(np.arange(0.60, 1.05, 0.05), 3)
M_NE_GRID = np.round(np.arange(0.50, 1.05, 0.05), 3)
D_NE_GRID = np.array([0.00, 0.05, 0.10, 0.20, 0.30])
DELTA_GRID = np.array([0.01, 0.03, 0.05, 0.1, 0.15])


# ---------------------------------------------------------------------------------------------------------------
# Reference curves
# ---------------------------------------------------------------------------------------------------------------
def halfcell_curves():
    """Normalized half-cell curves of every replicate: {(curve, replicate): (q, V)}."""
    out = {}
    for name, (sheet, mass, factor) in HALF_CELLS.items():
        for k, (q, v) in enumerate(read_sheet(sheet, 6)):
            a, b = np.argmin(q), np.argmax(q)
            out[(name, k)] = (q[a:b] / mass * factor, v[a:b])
    return out


def halfcell_model(curves, ne=None, v_offset=0.0, pe_cap_scale=1.0):
    """[q_PE, V_PE, q_NE, V_NE]. Defaults: the model of the paper. Perturbations (Table B.2(b)):
    ne           -- another graphite curve (key of ``curves``), rescaled to the reference capacity (shape only)
    v_offset     -- constant offset (V) added to the PE potential
    pe_cap_scale -- factor on the PE specific capacity (mass-loading error)"""
    qP, vP = curves[REFERENCE['PE']]
    qN, vN = curves[REFERENCE['NE']]
    if ne is not None:
        qa, va = curves[ne]
        qN, vN = qa * (qN.max() / np.max(qa)), va
    return [qP * pe_cap_scale, vP + v_offset, qN, vN]


# ---------------------------------------------------------------------------------------------------------------
# Forward model and simulation dataset
# ---------------------------------------------------------------------------------------------------------------
def simulate_fullcell(halfcell, m_P, m_N, d_P, d_N, V_min=2.0, V_max=3.6, interp_len=500, n_points=100):
    """Full-cell charge curve between V_min and V_max. Returns Q, V(Q), V grid, dV/dQ, dQ/dV(V), LII."""
    q_PE_hc, V_PE_hc, q_NE_hc, V_NE_hc = halfcell
    q_PE_sim = np.linspace(q_PE_hc.min(), q_PE_hc.max(), interp_len)
    q_NE_sim = np.linspace(q_NE_hc.min(), q_NE_hc.max(), interp_len)
    V_PE_sim = PchipInterpolator(q_PE_hc, V_PE_hc)(q_PE_sim)
    V_NE_sim = PchipInterpolator(q_NE_hc, V_NE_hc)(q_NE_sim)
    Q_PE = q_PE_sim * m_P - d_P
    Q_NE = q_NE_sim * m_N - d_N
    mask_PE = Q_PE >= 0.0
    mask_NE = Q_NE >= 0.0
    V_PE_interp = interp1d(Q_PE[mask_PE], V_PE_sim[mask_PE], fill_value='extrapolate', kind='linear')
    V_NE_interp = interp1d(Q_NE[mask_NE], V_NE_sim[mask_NE],
                           fill_value=(float(V_NE_sim[mask_NE][0]), 0.01), bounds_error=False)
    Q_dense = np.linspace(0.0, Q_PE[mask_PE].max(), n_points * 5)
    V_cell = V_PE_interp(Q_dense) - V_NE_interp(Q_dense)
    mask_window = (V_cell >= V_min) & (V_cell <= V_max)
    if mask_window.sum() < 5:
        mask_window = np.ones(len(Q_dense), dtype=bool)
    Q_win = Q_dense[mask_window]
    V_win = V_cell[mask_window]
    Q_fc = np.linspace(0.0, Q_win[-1] - Q_win[0], n_points)
    V_fc = PchipInterpolator(Q_win - Q_win[0], V_win)(Q_fc)
    dVdQ_fc = np.gradient(V_fc, Q_fc)
    V_fc_interp_V = np.linspace(V_win.min(), V_win.max(), n_points)
    _, unique_indices = np.unique(V_win, return_index=True)
    Q_fc_interp_V = PchipInterpolator(V_win[unique_indices], Q_win[unique_indices])(V_fc_interp_V)
    dQdV_fc = np.gradient(Q_fc_interp_V, V_fc_interp_V)
    LII = m_P + (d_N - d_P) / q_PE_hc.max()
    return Q_fc, V_fc, V_fc_interp_V, dVdQ_fc, dQdV_fc, LII


def simulation_grid():
    return [(m_P, m_N, round(d_N + dl, 4), d_N)
            for m_P, m_N, d_N, dl in itertools.product(M_PE_GRID, M_NE_GRID, D_NE_GRID, DELTA_GRID)]


def simulate_library(halfcell, combos=None):
    """Simulation dataset: 50 dQ/dV features, m_PE, m_NE, LII, d_P, d_N for every parameter set."""
    rows = []
    for m_P, m_N, d_P, d_N in combos or simulation_grid():
        try:
            _, _, V, _, dqdv, LII = simulate_fullcell(halfcell, m_P, m_N, d_P, d_N)
        except Exception:                      # skips the rare failed simulation of a perturbed model
            continue
        rows.append(np.r_[to_features(V, dqdv), m_P, m_N, LII, d_P, d_N])
    return pd.DataFrame(rows, columns=FEATURES + TARGETS + ['d_P', 'd_N'])


# ---------------------------------------------------------------------------------------------------------------
# Half-cell fit (labels)
# ---------------------------------------------------------------------------------------------------------------
def fit_voltage(x, Q, halfcell, n=500):
    """Full-cell voltage at the capacities Q of a measured curve, as computed in the fit."""
    qP, vP, qN, vN = halfcell
    m_P, m_N, d_P, d_N = x
    qp, qn = np.linspace(np.min(qP), np.max(qP), n), np.linspace(np.min(qN), np.max(qN), n)
    VP, VN = PchipInterpolator(qP, vP)(qp), PchipInterpolator(qN, vN)(qn)
    QP, QN = qp * m_P - d_P, qn * m_N - d_N
    i0, i1 = np.argmin(np.abs(QP)), np.argmax(QP)
    j0, j1 = np.argmin(np.abs(QN)), np.argmax(QN)
    fP = interp1d(QP[i0:i1], VP[i0:i1], fill_value='extrapolate')
    fN = interp1d(QN[j0:j1], VN[j0:j1], fill_value=(1.5, 0.01), bounds_error=False)
    return fP(Q) - fN(Q)


def objectives(x, curve, halfcell):
    """Fitting errors f1-f4 of [207]: voltage end points, V-Q curve, first dV/dQ peak, dV/dQ curve."""
    Q, V, dVdQ = curve['Q'], curve['V'], curve['dVdQ']
    Vf = fit_voltage(x, Q, halfcell)
    f1 = np.mean((np.max(Vf) - np.max(V)) ** 2) + np.sqrt(np.mean((np.min(Vf) - np.min(V)) ** 2)) / 2
    f2 = np.mean((Vf - V) ** 2)
    uQ, u = np.unique(Q, return_index=True)
    dVdQ_sim = np.diff(Vf[u]) / np.diff(uQ)
    dVdQ_sim = np.append(dVdQ_sim, dVdQ_sim[-1])
    try:
        pe = find_peaks(dVdQ, distance=20, prominence=0.05)[0][0]
        ps = find_peaks(dVdQ_sim, distance=20, prominence=0.05)[0][0]
        f3 = np.mean((Q[ps] - Q[pe]) ** 2) + np.mean((dVdQ_sim[pe - 8:pe + 8] - dVdQ[pe - 8:pe + 8]) ** 2)
    except Exception:
        f3 = 1
    clean = dVdQ < 0.4
    f4 = np.mean((dVdQ_sim[clean] - dVdQ[clean]) ** 2)
    return np.array([f1, f2, f3, f4])


class _FitProblem(ElementwiseProblem):
    def __init__(self, curve, halfcell, objs):
        super().__init__(n_var=4, n_obj=len(objs), n_ieq_constr=1, xl=BOUNDS[0], xu=BOUNDS[1])
        self.curve, self.halfcell, self.objs = curve, halfcell, list(objs)

    def _evaluate(self, x, out, *args, **kwargs):
        out['F'] = objectives(x, self.curve, self.halfcell)[self.objs]
        out['G'] = [x[3] - x[2] + 1e-4]                         # d_NE < d_PE


def balanced_solution(F, X):
    """Pareto solution closest to the ideal point in the normalized objective space."""
    Fn = (F - F.min(axis=0)) / (F.max(axis=0) - F.min(axis=0) + 1e-10)
    return X[np.argmin(np.linalg.norm(Fn, axis=1))]


def fit(curve, halfcell, objs=(0, 1), seed=1):
    """NSGA-II fit (population 50, 100 generations) of one charge curve; the labels use f1 and f2."""
    res = minimize(_FitProblem(curve, halfcell, objs), NSGA2(pop_size=50), ('n_gen', 100), seed=seed, verbose=False)
    return balanced_solution(res.F, res.X)


def lii(x, q_max):
    """Lithium inventory index of half-cell parameters x."""
    return (x[0] * q_max - (x[2] - x[3])) / q_max


def local_uncertainty(curve, theta, halfcell, h=2e-3):
    """Gauss-Newton (Laplace) approximation of the fit uncertainty: Cov = s^2 (J^T J)^-1 of the V-Q residual."""
    q_max = np.max(halfcell[0])
    theta = np.asarray(theta, float)
    resid = lambda th: fit_voltage(th, curve['Q'], halfcell) - curve['V']
    r0 = resid(theta)
    J = np.column_stack([(resid(theta + h * e) - resid(theta - h * e)) / (2 * h) for e in np.eye(4)])
    cov = r0 @ r0 / (J.shape[0] - J.shape[1]) * np.linalg.pinv(J.T @ J)
    g = np.array([1.0, 0.0, -1.0 / q_max, 1.0 / q_max])                 # dLII / dtheta
    std = np.sqrt(np.clip(np.diag(cov), 0, None))
    return {'sd m_PE': std[0], 'sd m_NE': std[1], 'sd d_P': std[2], 'sd d_N': std[3],
            'sd LII': float(np.sqrt(max(g @ cov @ g, 0))), 'corr': cov / np.outer(std, std)}


# ---------------------------------------------------------------------------------------------------------------
# Simulated vs. measured curves
# ---------------------------------------------------------------------------------------------------------------
def compare_to_measurement(halfcell, theta, curve):
    """Simulate a cell with theta = (m_PE, m_NE, d_PE, d_NE) and compare with its measured charge curve:
    capacity error (%), V-Q RMSE (mV) and dQ/dV RMSE normalized by the measured peak height (%)."""
    Q_fc, V_fc, V_i, _, dqdv, _ = simulate_fullcell(halfcell, *theta)
    Qm, Vm = curve['Q'], curve['V']
    sel = Qm <= min(Q_fc[-1], Qm[-1])
    v_sim = np.interp(Qm[sel], Q_fc, V_fc)
    feat = to_features(V_i, dqdv)
    return {'capacity error (%)': 100 * (Q_fc[-1] - curve['Q_max']) / curve['Q_max'],
            'V-Q RMSE (mV)': 1000 * np.sqrt(np.mean((v_sim - Vm[sel]) ** 2)),
            'dQ/dV NRMSE (%)': 100 * np.sqrt(np.mean((feat - curve['feat']) ** 2)) / np.max(curve['feat']),
            'feat': feat}


def reconstruct(pred, halfcell, curve, dN_grid=np.linspace(0, 0.5, 26)):
    """Charge curve implied by predicted (m_PE, m_NE, LII). (m_PE, LII) fix d_PE - d_NE; d_NE is not predicted
    and is chosen on a grid to best match the measured curve. LII > m_PE (infeasible) uses the smallest offset."""
    q_max = np.max(halfcell[0])
    mP, mN, L = [float(v) for v in pred]
    delta = max((mP - L) * q_max, 0.005)
    best = None
    for dN in dN_grid:
        try:
            r = compare_to_measurement(halfcell, (max(mP, 0.05), max(mN, 0.05), dN + delta, dN), curve)
        except Exception:
            continue
        if best is None or r['V-Q RMSE (mV)'] < best['V-Q RMSE (mV)']:
            best = r
    return best or {'capacity error (%)': np.nan, 'V-Q RMSE (mV)': np.nan, 'dQ/dV NRMSE (%)': np.nan, 'feat': None}
