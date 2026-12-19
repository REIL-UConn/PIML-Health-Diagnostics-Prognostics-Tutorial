# PIML tutorial: battery degradation diagnostics

Code and data for the tutorial example (Sec. 9 and Appendix B) of

> C. Hu, Z. Hu, S. Navidi, T. Li, H. Liu, M. Arias Chao, H. Lu, A. Downey, E. J. Cross, S. Laflamme,
> *Physics-Informed Machine Learning for Health Diagnostics and Prognostics: A Review and Tutorial*,
> Mechanical Systems and Signal Processing (under review).

The example estimates three degradation parameters (m_PE, m_NE, LII) of 23 LFP/graphite coin cells from their dQ/dV curves. It compares two baselines ("Experimental data only", "Simulated data only") with four PIML approaches: data augmentation (A2), transfer learning (A3), and delta learning (A4, A5).

## Quick start

```bash
git clone https://github.com/REIL-UConn/PIML-Health-Diagnostics-Prognostics-Tutorial
cd PIML-Health-Diagnostics-Prognostics-Tutorial
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab battery_degradation_diagnostics.ipynb   # then Run > Run All Cells
```

To run it without opening Jupyter:

```bash
jupyter nbconvert --to notebook --execute --inplace battery_degradation_diagnostics.ipynb
```

`battery_degradation_diagnostics.ipynb` runs everything in the order of the manuscript, takes about 30 min on a laptop CPU, and writes all figures (PDF) and tables (CSV) to `results/`. The notebook is stored with its outputs, so you can check the results without running it. Tested with Python 3.12 on Windows 11. On Linux, install the CPU build of PyTorch first (`pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu`).

## Where each result is

| Manuscript | Notebook section | Output in `results/` |
|---|---|---|
| Table 6, preprocessing, simulation dataset, labels | 9.1 | `table6_groups_splits.csv` |
| Label uncertainty and labels vs. design values (App. B.2) | 9.1 | `appB2_label_uncertainty.csv` |
| Listings of Sec. 9.2 (as printed) | 9.2 | – |
| Figs. 23, 24, B.1; paired comparison; training-cell resampling | 9.4.1 | `fig23_*`, `fig24_*`, `figB1_*` |
| Fig. 25, Table B.1, Fig. B.2 | 9.4.2 | `fig25_*`, `tableB1_*`, `figB2_*` |
| Figs. 26, B.4, B.5, 27; CV-gated delta learning | 9.4.3 | `fig26_*`, `figB4*`, `figB5*`, `fig27_*`, `delta_cv_gated.csv` |
| Tables B.2, B.3; physical consistency; Fig. B.3 | 9.4.4 | `tableB2_*`, `tableB3_*`, `physical_consistency.csv`, `figB3_*` |

Fig. 22 is a schematic and is not generated here.

## Data

| File | Content |
|---|---|
| `data/LFP_Data.xlsx` | Raw data: C/20 charge curves of the full cells and the half-cell reference curves |
| `data/groups.csv` | The ten degradation groups: sheet in the raw file, fabrication, design values (Table 6) |
| `data/ML_real_dataset.csv` | The 23 experimental cells: `cell_id` (`<group>#<replicate>`), group, labels `m_PE`, `m_NE`, `LII` and slippages `d_P`, `d_N` from the half-cell fit, 50 dQ/dV features (mAh/V, 3.0–3.6 V) |
| `data/ML_sim_dataset.csv` | The 2,475 simulations: the same features, `m_P` (m_PE), `m_N` (m_NE), `LII`, `d_P`, `d_N` |

The train-test splits S1–S6 are defined in `src/evaluation.py` (`SPLITS`). The raw data are the ISU-UConn LFP/Graphite Emulated Degradation Dataset (https://digitalcommons.lib.uconn.edu/reil_datasets/6/). Please cite T. Li et al., *Benchmarking half-cell model fitting approaches for lithium-ion battery degradation diagnostics*, eTransportation (2026) 100593, when you use the data.

## Code

| Module | Content |
|---|---|
| `src/data.py` | Loading; raw charge curves → dQ/dV features |
| `src/halfcell.py` | Half-cell model, simulation dataset, label fitting (NSGA-II), curve reconstruction |
| `src/approaches.py` | The six approaches of Sec. 9.2 as functions |
| `src/evaluation.py` | Splits, MAPE/MAE, bootstrap confidence intervals, hyperparameter selection within the training cells |
| `src/analyses.py` | One function per analysis of Sec. 9.4 and Appendix B |
| `src/plots.py` | Figures |

## Reproducibility

- All random steps are seeded. With the pinned versions, the notebook reproduces the values in the manuscript.
- Results of transfer learning (A3, PyTorch) can change in the last digits on other CPUs or library versions.
- Refitting the labels (notebook Sec. 9.1) depends on the platform and library versions (NSGA-II). LII is reproduced within 0.01, but m_PE can differ by up to ~0.15 for a few cells because it is almost interchangeable with the PE slippage (App. B.2). All analyses use the stored labels.
- Timings (Table B.3) depend on the machine. The manuscript values were measured on an Intel Core i7-12800H.

## Citation

```bibtex
@article{hu2026piml,
  title   = {Physics-Informed Machine Learning for Health Diagnostics and Prognostics: A Review and Tutorial},
  author  = {Hu, Chao and Hu, Zhen and Navidi, Sina and Li, Tingkai and Liu, Han and Arias Chao, Manuel and Lu, Hao and Downey, Austin and Cross, Elizabeth J. and Laflamme, Simon},
  journal = {Mechanical Systems and Signal Processing},
  note    = {Under review},
  year    = {2026}
}
```
