"""Differentiable surrogate of the twin's cycle-level observables.

A small multilayer perceptron maps standardised log patient parameters and body-size
covariates to the cycle-averaged log mean and log SD of each observable and the
log-odds of sustained ovulation. It is trained on a prior-predictive library of full
model simulations and makes NUTS sampling of the twin posterior tractable. Posterior
draws are always re-simulated with the full model before any result is reported.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from ..calibrate.vpop import SUMMARY_VARS
from ..params.registry import ParameterRegistry

COVARIATES = ("W0", "height_m")


def output_columns() -> list[str]:
    return [f"mlog_{v}" for v in SUMMARY_VARS] + [f"slog_{v}" for v in SUMMARY_VARS]


@dataclass
class Surrogate:
    inputs: list[str]
    outputs: list[str]
    x_mean: np.ndarray
    x_sd: np.ndarray
    y_mean: np.ndarray
    y_sd: np.ndarray
    weights: list[tuple[np.ndarray, np.ndarray]]
    metrics: dict

    def _forward(self, xs: jnp.ndarray) -> jnp.ndarray:
        h = (xs - self.x_mean) / self.x_sd
        for i, (W, b) in enumerate(self.weights):
            h = h @ W + b
            if i < len(self.weights) - 1:
                h = jnp.tanh(h)
        return h

    def predict_raw(self, xs: jnp.ndarray) -> jnp.ndarray:
        """Inputs in model units (log parameters, covariates); returns outputs + ovulation logit."""
        h = self._forward(xs)
        n = len(self.outputs)
        y = h[..., :n] * self.y_sd + self.y_mean
        return jnp.concatenate([y, h[..., n:]], axis=-1)

    def encode(self, values: dict[str, jnp.ndarray]) -> jnp.ndarray:
        cols = []
        for name in self.inputs:
            v = jnp.asarray(values[name])
            cols.append(jnp.log(v) if name not in ("height_m",) else v)
        return jnp.stack(cols, axis=-1)

    def save(self, path: Path) -> None:
        payload = {
            "inputs": self.inputs, "outputs": self.outputs,
            "x_mean": self.x_mean.tolist(), "x_sd": self.x_sd.tolist(),
            "y_mean": self.y_mean.tolist(), "y_sd": self.y_sd.tolist(),
            "weights": [[W.tolist(), b.tolist()] for W, b in self.weights],
            "metrics": self.metrics,
        }
        path.write_text(json.dumps(payload))

    @classmethod
    def load(cls, path: Path) -> Surrogate:
        d = json.loads(path.read_text())
        return cls(d["inputs"], d["outputs"], np.asarray(d["x_mean"]), np.asarray(d["x_sd"]),
                   np.asarray(d["y_mean"]), np.asarray(d["y_sd"]),
                   [(np.asarray(W), np.asarray(b)) for W, b in d["weights"]], d.get("metrics", {}))


def _init(key, sizes):
    params = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        key, sub = jax.random.split(key)
        params.append((jax.random.normal(sub, (a, b)) * np.sqrt(1.0 / a), jnp.zeros(b)))
    return params


def train_surrogate(params: pd.DataFrame, labs: pd.DataFrame, hidden: int = 96, epochs: int = 3000,
                    lr: float = 3e-3, seed: int = 0, val_frac: float = 0.15) -> Surrogate:
    reg = ParameterRegistry.load()
    inputs = reg.patient_parameters() + list(COVARIATES)
    outputs = output_columns()
    valid = labs["valid"].fillna(False).to_numpy(bool)
    P = params.loc[valid].reset_index(drop=True)
    L = labs.loc[valid].reset_index(drop=True)
    X = np.column_stack([np.log(P[c].to_numpy(float)) if c != "height_m" else P[c].to_numpy(float)
                         for c in inputs])
    Y = L[outputs].to_numpy(float)
    ov = L["ovulatory"].to_numpy(float)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    n_val = int(val_frac * len(X))
    va, tr = perm[:n_val], perm[n_val:]
    x_mean, x_sd = X[tr].mean(0), X[tr].std(0) + 1e-9
    y_mean, y_sd = Y[tr].mean(0), Y[tr].std(0) + 1e-9
    Xs = jnp.asarray((X - x_mean) / x_sd)
    Ys = jnp.asarray((Y - y_mean) / y_sd)
    O = jnp.asarray(ov)
    sizes = [X.shape[1], hidden, hidden, Y.shape[1] + 1]
    w = _init(jax.random.PRNGKey(seed), sizes)

    def forward(w, x):
        h = x
        for i, (W, b) in enumerate(w):
            h = h @ W + b
            if i < len(w) - 1:
                h = jnp.tanh(h)
        return h

    def loss(w, idx):
        h = forward(w, Xs[idx])
        mse = jnp.mean((h[:, :-1] - Ys[idx]) ** 2)
        logit = h[:, -1]
        bce = jnp.mean(jax.nn.softplus(logit) - O[idx] * logit)
        l2 = 1e-5 * sum(jnp.sum(W ** 2) for W, _ in w)
        return mse + 0.5 * bce + l2

    grad = jax.jit(jax.value_and_grad(loss))
    m = jax.tree_util.tree_map(jnp.zeros_like, w)
    v = jax.tree_util.tree_map(jnp.zeros_like, w)
    b1, b2, eps = 0.9, 0.999, 1e-8
    tr_idx = jnp.asarray(tr)
    for t in range(1, epochs + 1):
        _, g = grad(w, tr_idx)
        m = jax.tree_util.tree_map(lambda a, b: b1 * a + (1 - b1) * b, m, g)
        v = jax.tree_util.tree_map(lambda a, b: b2 * a + (1 - b2) * b * b, v, g)
        step = lr * (0.1 ** (t / epochs))
        c1, c2 = 1 - b1 ** t, 1 - b2 ** t
        w = jax.tree_util.tree_map(
            lambda p, a, b, step=step, c1=c1, c2=c2: p - step * (a / c1) / (jnp.sqrt(b / c2) + eps), w, m, v)

    hv = forward(w, Xs[va])
    pred = np.asarray(hv[:, :-1]) * y_sd + y_mean
    r2 = {}
    for j, c in enumerate(outputs):
        resid = Y[va, j] - pred[:, j]
        r2[c] = float(1 - resid.var() / (Y[va, j].var() + 1e-12))
    acc = float(np.mean((np.asarray(hv[:, -1]) > 0) == (ov[va] > 0.5)))
    metrics = {"n_train": int(len(tr)), "n_val": int(n_val), "r2_val": r2, "ovulatory_accuracy_val": acc}
    return Surrogate(inputs, outputs, x_mean, x_sd, y_mean, y_sd,
                     [(np.asarray(W), np.asarray(b)) for W, b in w], metrics)
