"""Patient-specific attractor analysis: lock-in score and basin geometry.

The tipping-point formulation treats anovulation as a stable attractor of the coupled
model. For a patient parameter set we

1. integrate from a standard early-follicular state to the patient's own long-run
   state y_a (the attractor reached without intervention);
2. take reference states y_h(phi) sampled across the ovulatory cycle of the healthy
   reference twin (with the patient's own body weight and no drug exposure);
3. integrate from mixtures y(lambda) = (1 - lambda) y_a + lambda y_h(phi) and record
   whether the patient's dynamics then sustain ovulatory cycling.

The basin-boundary position lambda* (the smallest mixing fraction that leads to
sustained cycling) measures how far the patient's state must be displaced toward an
ovulatory cycle before her own dynamics keep cycling; it classifies the regime as
ovulatory, bistable or anovulatory-monostable.

The lock-in score is graded over the whole probe grid: one minus the mean ovulation
yield, where the yield of each start is the number of ovulations over the horizon
divided by the number a regular 28-day cycle would give (capped at 1). A twin that
cycles from every start scores near 0. A monostable anovulatory twin that still shows
a few transient cycles after being placed in an ovulatory state scores below one that
collapses at once, so the score ranks twins within the monostable regime as well.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ..models.coupled import default_initial_state
from ..models.state import IDX
from ..simulate.solver import SolverConfig, solve
from .cycles import ovulation_times

DRUG_AND_BODY = ("W", "D_met", "D_let", "D_glp", "D_ino", "D_coc", "D_gan", "OV")


@dataclass(frozen=True)
class LockInResult:
    lock_in: float
    regime: str
    mean_boundary: float
    lambda_star: list[float]
    basin_fraction: float
    own_attractor_ovulatory: bool
    own_ovulations: int
    lambdas: list[float]
    cycling_grid: list[list[bool]]
    yield_grid: list[list[float]]

    def to_dict(self) -> dict:
        return asdict(self)


def attractor_state(p: dict, burn_in: float = 180.0, y0: jnp.ndarray | None = None) -> tuple[jnp.ndarray, int]:
    """Long-run state from the standard initial condition and the number of ovulations in
    the last 90 days of burn-in."""
    y0 = default_initial_state(p) if y0 is None else y0
    ts, ys = solve(p, burn_in, y0=y0, n_save=int(burn_in * 4) + 1)
    P4 = np.asarray(ys[:, IDX["P4"]])
    n = int(np.sum(ovulation_times(np.asarray(ts), P4) >= burn_in - 90.0))
    return ys[-1], n


def reference_phase_states(p_ref: dict, n_phases: int = 6, burn_in: float = 180.0,
                           span: float = 56.0) -> jnp.ndarray:
    """States sampled evenly in time over ``span`` days of the reference twin's cycle."""
    y_end, _ = attractor_state(p_ref, burn_in)
    ts, ys = solve(p_ref, span, y0=y_end, n_save=int(span * 4) + 1)
    idx = np.linspace(0, len(ts) - 1, n_phases, endpoint=False).astype(int)
    return ys[idx]


def _transplant(y_h: jnp.ndarray, y_a: jnp.ndarray) -> jnp.ndarray:
    """Keep the patient's weight and drug states when importing a reference state."""
    for name in DRUG_AND_BODY:
        y_h = y_h.at[..., IDX[name]].set(y_a[..., IDX[name]])
    return y_h


def _cycles_from(p: dict, y0s: jnp.ndarray, horizon: float,
                 config: SolverConfig) -> tuple[np.ndarray, np.ndarray]:
    n_save = int(horizon * 4) + 1

    def one(y0):
        return solve(p, horizon, y0=y0, n_save=n_save, config=config)[1][:, IDX["P4"]]

    P4 = np.asarray(jax.vmap(one)(y0s))
    ts = np.linspace(0.0, horizon, n_save)
    window = min(90.0, horizon - 20.0)
    expected = max(np.floor(horizon / 28.0), 1.0)
    cycling, yields = [], []
    for row in P4:
        if not np.all(np.isfinite(row)):
            cycling.append(False)
            yields.append(0.0)
            continue
        times = ovulation_times(ts, row)
        cycling.append(int(np.sum(times >= horizon - window)) >= 2)
        yields.append(float(min(times.size / expected, 1.0)))
    return np.asarray(cycling), np.asarray(yields)


def lock_in_score(p: dict, p_ref: dict, n_phases: int = 6, n_lambda: int = 6, horizon: float = 150.0,
                  burn_in: float = 180.0, phase_states: jnp.ndarray | None = None,
                  config: SolverConfig = SolverConfig()) -> LockInResult:
    y_a, own_n = attractor_state(p, burn_in)
    own_ovulatory = own_n >= 2
    if phase_states is None:
        phase_states = reference_phase_states(p_ref, n_phases, burn_in)
    y_h = _transplant(phase_states, jnp.broadcast_to(y_a, phase_states.shape))
    lambdas = np.linspace(0.0, 1.0, n_lambda)
    grid, ygrid = [], []
    for lam in lambdas:
        y0s = (1.0 - lam) * y_a[None, :] + lam * y_h
        c, yv = _cycles_from(p, y0s, horizon, config)
        grid.append(c)
        ygrid.append(yv)
    cyc = np.stack(grid, axis=1)  # phases x lambdas
    yld = np.stack(ygrid, axis=1)
    lam_star = []
    for row in cyc:
        hits = np.where(row)[0]
        lam_star.append(float(lambdas[hits[0]]) if hits.size else 1.0)
    if own_ovulatory:
        lam_star = [0.0 for _ in lam_star]
    boundary = float(np.mean(lam_star))
    score = 0.0 if own_ovulatory else float(1.0 - yld.mean())
    never = not cyc.any()
    if own_ovulatory:
        regime = "ovulatory"
    elif never:
        regime = "anovulatory-monostable"
    else:
        regime = "bistable"
    return LockInResult(
        lock_in=score,
        regime=regime,
        mean_boundary=boundary,
        lambda_star=lam_star,
        basin_fraction=float(cyc.mean()),
        own_attractor_ovulatory=own_ovulatory,
        own_ovulations=own_n,
        lambdas=lambdas.tolist(),
        cycling_grid=cyc.tolist(),
        yield_grid=np.round(yld, 3).tolist(),
    )
