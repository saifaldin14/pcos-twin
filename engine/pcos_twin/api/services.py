"""Service functions behind the API (also usable from scripts and notebooks)."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import jax
import numpy as np

from .. import DISCLAIMER
from ..models.coupled import default_initial_state, observables
from ..params.registry import ParameterRegistry
from ..simulate.solver import SolverConfig, solve
from ..stability.basin import attractor_state, lock_in_score, reference_phase_states
from ..stability.cycles import summarise_cycles
from ..stability.intervene import LEVERS, apply_regimen, candidate_regimens, evaluate_regimens

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.environ.get("PCOS_TWIN_DATA", ROOT / "data" / "derived"))
SERIES_KEYS = ("LH", "FSH", "E2", "P4", "T", "SHBG", "free_T", "AMH", "insulin", "glucose", "weight",
               "AFC_per_ovary", "lead_follicle_mm", "pulse_freq", "eff_met", "eff_let", "eff_glp", "eff_ino",
               "eff_coc", "eff_gan")
SUMMARY_KEYS = ("LH", "FSH", "LH_FSH_ratio", "E2", "T", "SHBG", "free_T", "FAI", "AMH", "insulin",
                "glucose", "HOMA_IR", "BMI", "AFC_per_ovary")


def registry() -> ParameterRegistry:
    return ParameterRegistry.load()


def build_params(preset: str | None, overrides: dict[str, float] | None) -> dict[str, float]:
    return registry().build(preset, overrides)


@lru_cache(maxsize=1)
def _reference_phases():
    p_ref = ParameterRegistry.to_jax(registry().build("healthy"))
    return reference_phase_states(p_ref)


def simulate_scenario(preset: str | None, overrides: dict[str, float], days: float, burn_in: float,
                      regimen: dict[str, float] | None, treatment_days: float, points_per_day: int = 2) -> dict:
    p = build_params(preset, overrides)
    pj = ParameterRegistry.to_jax(p)
    y0 = default_initial_state(pj)
    if burn_in > 0:
        y0, _ = attractor_state(pj, burn_in, y0)
    q = apply_regimen(p, regimen or {}, treatment_days)
    qj = ParameterRegistry.to_jax(q)
    n_save = int(days * points_per_day) + 1
    ts, ys = solve(qj, days, y0=y0, n_save=n_save, config=SolverConfig(max_steps=100_000))
    obs = jax.vmap(lambda t, y: observables(t, y, qj))(ts, ys)
    ts_np = np.asarray(ts)
    obs_np = {k: np.asarray(v) for k, v in obs.items()}
    if not np.all(np.isfinite(obs_np["P4"])):
        raise RuntimeError("integration failed for this scenario (non-finite state)")
    t_treat = min(treatment_days, days) if regimen else days
    cycles = {
        "all": summarise_cycles(ts_np, obs_np["P4"]).to_dict(),
        "treatment": summarise_cycles(ts_np, obs_np["P4"], 0.0, t_treat).to_dict(),
        "follow_up": summarise_cycles(ts_np, obs_np["P4"], t_treat, days).to_dict() if regimen else None,
    }
    return {
        "scenario": preset or "custom",
        "overrides": overrides,
        "regimen": regimen or {},
        "t": ts_np.round(3).tolist(),
        "series": {k: np.round(obs_np[k], 4).tolist() for k in SERIES_KEYS},
        "summary": {k: float(np.mean(obs_np[k])) for k in SUMMARY_KEYS},
        "cycles": cycles,
        "disclaimer": DISCLAIMER,
    }


def lock_in(preset: str | None, overrides: dict[str, float], n_phases: int = 6, n_lambda: int = 6) -> dict:
    p = ParameterRegistry.to_jax(build_params(preset, overrides))
    p_ref = ParameterRegistry.to_jax(registry().build("healthy"))
    phases = _reference_phases() if n_phases == 6 else None
    res = lock_in_score(p, p_ref, n_phases=n_phases, n_lambda=n_lambda, phase_states=phases)
    return res.to_dict() | {"disclaimer": DISCLAIMER}


def intervene(preset: str | None, overrides: dict[str, float], levers: list[str] | None, max_combo: int,
              treatment_days: float, follow_up_days: float) -> dict:
    p = build_params(preset, overrides)
    regs = candidate_regimens(levers, max_combo)
    res = evaluate_regimens(p, regs, treatment_days, follow_up_days)
    return res.to_dict() | {"levers": {k: vars(v) for k, v in LEVERS.items()}, "disclaimer": DISCLAIMER}


def load_json(name: str) -> dict | None:
    path = DATA_DIR / name
    return json.loads(path.read_text()) if path.exists() else None


@lru_cache(maxsize=1)
def _surrogate():
    from ..identify.surrogate import Surrogate

    path = DATA_DIR / "surrogate.json"
    if not path.exists():
        raise FileNotFoundError("surrogate.json not found; run scripts/build_vpop.py first")
    return Surrogate.load(path)


def twin(labs: dict[str, float], weight_kg: float, height_m: float, regular_cycles: bool | None,
         num_samples: int = 600, n_predictive: int = 12, with_lock_in: bool = True) -> dict:
    from ..identify.twin import identify_twin

    post = identify_twin(_surrogate(), labs, weight_kg, height_m, regular_cycles,
                         num_warmup=max(300, num_samples // 2), num_samples=num_samples)
    base = registry().defaults()
    draws = post.draw_parameters(base, n_predictive)
    pred_rows = []
    for d in draws:
        pj = ParameterRegistry.to_jax(d)
        ts, ys = solve(pj, 240.0, n_save=961, config=SolverConfig(max_steps=100_000))
        obs = jax.vmap(lambda t, y, pj=pj: observables(t, y, pj))(ts, ys)
        ts_np = np.asarray(ts)
        o = {k: np.asarray(v) for k, v in obs.items()}
        if not np.all(np.isfinite(o["P4"])):
            continue
        m = ts_np >= 150.0
        cyc = summarise_cycles(ts_np, o["P4"], 150.0, 240.0)
        pred_rows.append({"ovulatory": cyc.ovulatory, **{k: float(np.mean(o[k][m])) for k in SUMMARY_KEYS}})
    predictive: dict = {"n": len(pred_rows)}
    if pred_rows:
        predictive["ovulatory_fraction"] = float(np.mean([r["ovulatory"] for r in pred_rows]))
        predictive["labs"] = {k: {"q05": float(np.quantile([r[k] for r in pred_rows], 0.05)),
                                  "median": float(np.median([r[k] for r in pred_rows])),
                                  "q95": float(np.quantile([r[k] for r in pred_rows], 0.95))}
                              for k in SUMMARY_KEYS}
    median_params = {k: v["median"] for k, v in post.summary.items()}
    median_params.update({"W0": weight_kg, "height_m": height_m})
    li = lock_in(None, median_params) if with_lock_in else None
    post_dict = post.to_dict()
    post_dict.pop("samples")
    return {"posterior": post_dict, "median_parameters": median_params, "predictive": predictive,
            "lock_in": li, "disclaimer": DISCLAIMER}
