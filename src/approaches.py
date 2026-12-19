"""The ElasticNet model, the two baselines and the four PIML approaches (A2-A5) of Sec. 9.2.

Every approach is a function f(ctx, X_train, y_train, X_test, **hyperparameters) -> predictions (n_test, 3), where
``ctx`` holds the simulation dataset and caches the models trained on it.
"""
import copy

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import ElasticNet
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, TARGETS

EO, SO = 'Experimental data only', 'Simulated data only'
A2, A3, A4, A5 = 'Data augmentation (A2)', 'Transfer learning (A3)', 'Delta learning (A4)', 'Delta learning (A5)'
ORDER = [EO, SO, A2, A3, A4, A5]
FAST = [m for m in ORDER if m != A3]                    # all but transfer learning (slow)
HC_FIT = 'Half-cell model fit'                          # physics-based baseline (Sec. 9.4.4)


def make_model(alpha=0.01, l1_ratio=0.5):
    """ElasticNet pipeline used by all approaches except A3."""
    base = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=20000)
    return Pipeline([
        ('x_scaler', StandardScaler()),
        ('reg', TransformedTargetRegressor(regressor=MultiOutputRegressor(base), transformer=StandardScaler())),
    ])


# ---------------------------------------------------------------------------------------------------------------
# Transfer learning (A3): MLP pre-trained on the simulations and fine-tuned with L2-SP on the experimental cells
# ---------------------------------------------------------------------------------------------------------------
# Candidate pre-training set-ups; one is selected per split with the training cells only (select_tl_config)
TL_CONFIGS = {
    'plain': dict(),
    'wd+noise0.5': dict(wd=1e-2, noise=0.5),
    'log+noise0.3': dict(log_features=True, noise=0.3),
    'dropout0.2+noise0.3': dict(dropout=0.2, noise=0.3),
    'noise1.0': dict(noise=1.0),
}


class TransferMLP:
    def __init__(self, hidden=(64, 64), seed=0, pre_steps=3000, pre_lr=3e-3, batch=256,
                 noise=0.0, dropout=0.0, wd=0.0, log_features=False):
        self.hidden, self.seed = hidden, seed
        self.pre_steps, self.pre_lr, self.batch = pre_steps, pre_lr, batch
        self.noise, self.dropout, self.wd, self.log_features = noise, dropout, wd, log_features

    def _f(self, X):
        X = np.asarray(X, float)
        return np.log1p(np.clip(X, 0, None)) if self.log_features else X

    def _build(self, n_in, n_out):
        import torch
        layers, d = [], n_in
        for h in self.hidden:
            layers += [torch.nn.Linear(d, h), torch.nn.ReLU()]
            if self.dropout:
                layers += [torch.nn.Dropout(self.dropout)]
            d = h
        return torch.nn.Sequential(*layers, torch.nn.Linear(d, n_out))

    def pretrain(self, Xs, ys):
        """Pre-train on the simulations (inputs and labels standardized with their statistics)."""
        import torch
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.xs, self.ys = StandardScaler().fit(self._f(Xs)), StandardScaler().fit(ys)
        X = torch.tensor(self.xs.transform(self._f(Xs)), dtype=torch.float32)
        Y = torch.tensor(self.ys.transform(ys), dtype=torch.float32)
        self.net = self._build(X.shape[1], Y.shape[1])
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.pre_lr, weight_decay=self.wd)
        for _ in range(self.pre_steps):
            idx = torch.as_tensor(rng.integers(0, len(X), self.batch))
            xb = X[idx] + self.noise * torch.randn_like(X[idx]) if self.noise else X[idx]
            loss = torch.mean((self.net(xb) - Y[idx]) ** 2)
            opt.zero_grad(); loss.backward(); opt.step()
        self.net.eval()
        return self

    def predict(self, X, net=None):
        import torch
        net = self.net if net is None else net
        net.eval()
        with torch.no_grad():
            Z = net(torch.tensor(self.xs.transform(self._f(X)), dtype=torch.float32)).numpy()
        return self.ys.inverse_transform(Z)

    def finetune(self, Xtr, ytr, l2sp=1e-2, steps=300, lr=1e-3):
        """Fine-tuned copy of the network: MSE on the cells + l2sp * ||theta - theta_0||^2 (Eq. 21)."""
        import torch
        torch.manual_seed(self.seed)
        net = copy.deepcopy(self.net)
        ref = [p.detach().clone() for p in net.parameters()]
        net.train()
        X = torch.tensor(self.xs.transform(self._f(Xtr)), dtype=torch.float32)
        Y = torch.tensor(self.ys.transform(ytr), dtype=torch.float32)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        for _ in range(steps):
            loss = torch.mean((net(X) - Y) ** 2) + l2sp * sum(torch.sum((p - r) ** 2) for p, r in zip(net.parameters(), ref))
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        return net


class SimContext:
    """One simulation dataset plus the models trained on it (cached, they do not use experimental labels)."""

    def __init__(self, sim_df, tl_seeds=(0, 1, 2, 3, 4)):
        self.df = sim_df.reset_index(drop=True)
        self.X, self.y = self.df[FEATURES].to_numpy(), self.df[TARGETS].to_numpy()
        self.tl_seeds = tuple(tl_seeds)
        self._pred, self._tl = {}, {}

    def predictor(self, alpha=0.01, l1_ratio=0.5):
        """ElasticNet trained on the simulations."""
        if (alpha, l1_ratio) not in self._pred:
            self._pred[(alpha, l1_ratio)] = make_model(alpha, l1_ratio).fit(self.X, self.y)
        return self._pred[(alpha, l1_ratio)]

    def tl_source(self, seed, config='noise1.0'):
        """Pre-trained network for one seed and one pre-training set-up of TL_CONFIGS."""
        if (config, seed) not in self._tl:
            self._tl[(config, seed)] = TransferMLP(seed=seed, **TL_CONFIGS[config]).pretrain(self.X, self.y)
        return self._tl[(config, seed)]

    def subset(self, mask):
        return SimContext(self.df[np.asarray(mask)], self.tl_seeds)


# ---------------------------------------------------------------------------------------------------------------
# Approaches
# ---------------------------------------------------------------------------------------------------------------
def exp_only(ctx, Xtr, ytr, Xte, alpha=0.01, l1_ratio=0.5, **_):
    return make_model(alpha, l1_ratio).fit(Xtr, ytr).predict(Xte)


def sim_only(ctx, Xtr, ytr, Xte, alpha=0.01, l1_ratio=0.5, **_):
    return ctx.predictor(alpha, l1_ratio).predict(Xte)


def data_augmentation(ctx, Xtr, ytr, Xte, alpha=0.01, l1_ratio=0.5, w_exp=1.0, **_):
    """A2: one model on simulations + experimental cells; w_exp = sample weight of each cell (simulations: 1)."""
    m = make_model(alpha, l1_ratio)
    Xa, ya = np.vstack([ctx.X, Xtr]), np.vstack([ctx.y, ytr])
    if w_exp == 1.0:
        m.fit(Xa, ya)
    else:
        m.fit(Xa, ya, reg__sample_weight=np.r_[np.ones(len(ctx.X)), np.full(len(Xtr), float(w_exp))])
    return m.predict(Xte)


def transfer_learning(ctx, Xtr, ytr, Xte, config='noise1.0', l2sp=1e-2, steps=300, lr=1e-3, **_):
    """A3: pre-trained MLP fine-tuned on the cells, averaged over five seeds."""
    srcs = [ctx.tl_source(s, config) for s in ctx.tl_seeds]
    return np.mean([s.predict(Xte, s.finetune(Xtr, ytr, l2sp, steps, lr)) for s in srcs], axis=0)


def delta_a4(ctx, Xtr, ytr, Xte, alpha=0.01, l1_ratio=0.5, p_alpha=0.01, p_l1_ratio=0.5, **_):
    """A4 (Eq. 13): simulation-trained predictor + corrector trained on its residuals."""
    P = ctx.predictor(p_alpha, p_l1_ratio)
    return P.predict(Xte) + make_model(alpha, l1_ratio).fit(Xtr, ytr - P.predict(Xtr)).predict(Xte)


def delta_a5(ctx, Xtr, ytr, Xte, alpha=0.01, l1_ratio=0.5, p_alpha=0.01, p_l1_ratio=0.5, **_):
    """A5 (Eq. 15): the predictor output is an extra input of a corrector that predicts the labels."""
    P = ctx.predictor(p_alpha, p_l1_ratio)
    Z = lambda X: np.hstack([X, P.predict(X)])
    return make_model(alpha, l1_ratio).fit(Z(Xtr), ytr).predict(Z(Xte))


APPROACHES = {EO: exp_only, SO: sim_only, A2: data_augmentation, A3: transfer_learning, A4: delta_a4, A5: delta_a5}


def run(ctx, Xtr, ytr, Xte, names=ORDER, hp=None):
    """Predictions of several approaches: {name: (n_test, 3)}. hp = {name: hyperparameters}."""
    hp = hp or {}
    return {n: APPROACHES[n](ctx, Xtr, ytr, Xte, **hp.get(n, {})) for n in names}


def tl_source_pred(ctx, X, config='noise1.0'):
    """Pre-trained network without fine-tuning (simulations only), averaged over the seeds."""
    return np.mean([ctx.tl_source(s, config).predict(X) for s in ctx.tl_seeds], axis=0)


def select_tl_config(ctx, Xtr, ytr, seeds=(0, 1)):
    """Pre-training set-up whose network best predicts the training cells (their labels are not used to fit it)."""
    err = {c: np.mean(np.abs((ytr - np.mean([ctx.tl_source(s, c).predict(Xtr) for s in seeds], axis=0)) / ytr)) * 100
           for c in TL_CONFIGS}
    return pd.Series(err).sort_values(kind='stable').index[0]
