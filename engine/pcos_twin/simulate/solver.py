"""Diffrax integration of the coupled model, single patient and batched."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import diffrax
import jax
import jax.numpy as jnp

from ..models.coupled import default_initial_state, observables, rhs


@dataclass(frozen=True)
class SolverConfig:
    rtol: float = 1e-5
    atol: float = 1e-7
    dt0: float = 0.01
    dtmax: float = 0.25
    max_steps: int = 200_000


def _term() -> diffrax.ODETerm:
    return diffrax.ODETerm(lambda t, y, p: rhs(cast(Any, t), y, p))


def solve(p: dict, t_end: float, y0: jnp.ndarray | None = None, t0: float = 0.0,
          n_save: int | None = None, config: SolverConfig = SolverConfig()) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Integrate from t0 to t_end and return (ts, ys) on a regular grid (4 points per day default)."""
    if y0 is None:
        y0 = default_initial_state(p)
    if n_save is None:
        n_save = int(round((t_end - t0) * 4)) + 1
    ts = jnp.linspace(t0, t_end, n_save)
    sol = diffrax.diffeqsolve(
        _term(),
        diffrax.Tsit5(),
        t0=t0,
        t1=t_end,
        dt0=config.dt0,
        y0=y0,
        args=p,
        saveat=diffrax.SaveAt(ts=ts),
        stepsize_controller=diffrax.PIDController(rtol=config.rtol, atol=config.atol, dtmax=config.dtmax),
        max_steps=config.max_steps,
        throw=False,
    )
    return cast(jnp.ndarray, sol.ts), cast(jnp.ndarray, sol.ys)


def observe(ts: jnp.ndarray, ys: jnp.ndarray, p: dict) -> dict[str, jnp.ndarray]:
    return jax.vmap(lambda t, y: observables(t, y, p))(ts, ys)


solve_jit = jax.jit(solve, static_argnames=("t_end", "t0", "n_save", "config"))
