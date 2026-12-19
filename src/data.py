"""Datasets, raw C/20 charge curves and dQ/dV features."""
import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

DATA_DIR = Path(__file__).resolve().parents[1] / 'data'
RAW_FILE = DATA_DIR / 'LFP_Data.xlsx'

TARGETS = ['m_PE', 'm_NE', 'LII']                      # degradation parameters (labels)
DESIGN = [f'design_{t}' for t in TARGETS]              # their design values (Table 6)
V_GRID = np.linspace(3.0, 3.6, 50)                     # voltages of the 50 dQ/dV features
FEATURES = [f'dQdV_V{v:.4f}' for v in V_GRID]
GROUPS = ['Fresh', 'LLI-1', 'LLI-2', 'LAM_NE-1', 'LAM_PE_LLI-1', 'LAM_PE_LLI-2', 'LAM_NE_LLI-1', 'LAM_NE_LLI-2',
          'All_mode-1', 'All_mode-2']                    # degradation groups, in the order of the data files


def load_groups():
    """Degradation groups: source sheet, fabrication and design values (Table 6)."""
    return pd.read_csv(DATA_DIR / 'groups.csv', index_col='degradation_mode')


def load():
    """Simulation dataset and experimental cells (with the design values of their group)."""
    sim = pd.read_csv(DATA_DIR / 'ML_sim_dataset.csv').rename(columns={'m_P': 'm_PE', 'm_N': 'm_NE'})
    real = pd.read_csv(DATA_DIR / 'ML_real_dataset.csv')
    real = real.join(load_groups()[DESIGN], on='degradation_mode')
    return sim, real


def read_sheet(sheet, step):
    """Charge curves [Q (mAh), V (V)] of all cells of one sheet of the raw file, for one step."""
    df = pd.read_excel(RAW_FILE, sheet_name=sheet)
    stamps = [c for c in df.columns if isinstance(c, datetime.datetime)]
    if stamps:                                          # keep the columns after the newest time stamp
        df = df.iloc[:, df.columns.get_loc(stamps[-1]) + 1:]
    df = df.drop(columns=[c for c in df.columns if 'Unnamed' in c or c.startswith('S')])
    curves = []
    for col in range(0, df.shape[1] - 1, 2):            # one (capacity, voltage) column pair per cell
        breaks = [0] + df.index[df.iloc[:, col].isna()].to_list() + [df.shape[0]]
        a, b = breaks[step], breaks[step + 1]
        end = df.iloc[a:b, col].idxmax()                 # end of the constant-current part
        qv = np.array([df.iloc[a + 1:end, col], df.iloc[a + 1:end, col + 1]])
        _, first = np.unique(qv[0], return_index=True)  # drop repeated capacity values
        curves.append(qv[:, np.sort(first)])
    return curves


def to_features(V, dQdV):
    """dQ/dV curve on the 50-point grid (3.0-3.6 V), zero outside the curve's voltage range."""
    return np.interp(V_GRID, np.asarray(V, float), np.asarray(dQdV, float), left=0.0, right=0.0)


def charge_curve(qv):
    """Measured charge curve on 100 equidistant capacities, its dV/dQ, and its dQ/dV features."""
    Q, V = qv
    Qi = np.linspace(0, max(Q), 100)
    Vi = PchipInterpolator(Q, V)(Qi)
    Vv = np.linspace(min(V), max(V), 100)
    _, u = np.unique(V, return_index=True)
    Qv = PchipInterpolator(V[u], Q[u])(Vv)
    return {'Q': Qi, 'V': Vi, 'dVdQ': np.gradient(Vi, Qi), 'Q_max': max(Q),
            'feat': to_features(Vv, np.gradient(Qv, Vv))}


def measured_curves():
    """Charge curves and features of all 23 cells, rebuilt from the raw file: {cell_id: curve}."""
    out = {}
    for group, row in load_groups().iterrows():
        for i, qv in enumerate(read_sheet(row['sheet'], row['step'])):
            out[f'{group}#{i}'] = charge_curve(qv)
    return out
