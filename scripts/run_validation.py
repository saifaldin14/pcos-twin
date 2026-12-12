"""Run the out-of-sample validation suite and write data/derived/validation_report.json.

Requires scripts/build_vpop.py to have produced vpop_library.parquet.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path

import jax
import numpy as np
import pandas as pd

from pcos_twin.calibrate.vpop import VirtualPopulation
from pcos_twin.models.coupled import observables
from pcos_twin.models.state import IDX
from pcos_twin.params.registry import ParameterRegistry
from pcos_twin.simulate.solver import SolverConfig, solve
from pcos_twin.stability.basin import attractor_state, lock_in_score, reference_phase_states
from pcos_twin.stability.cycles import ovulation_times
from pcos_twin.stability.intervene import apply_regimen
from pcos_twin.validate import benchmarks as B

ROOT = Path(__file__).resolve().parents[1]
CFG = SolverConfig(max_steps=100_000)


def patient_params(base: dict, row: pd.Series) -> dict:
    p = dict(base)
    p.update({k: float(v) for k, v in row.items() if k in base})
    return p


def healthy_summary(reg: ParameterRegistry) -> dict:
    p = ParameterRegistry.to_jax(reg.build("healthy"))
    ts, ys = solve(p, 240.0, n_save=961, config=CFG)
    obs = {k: np.asarray(v) for k, v in jax.vmap(lambda t, y: observables(t, y, p))(ts, ys).items()}
    ts = np.asarray(ts)
    m = ts >= 100
    times = ovulation_times(ts, obs["P4"])
    times = times[times >= 100]
    lead_at_ov = [float(obs["lead_follicle_mm"][max(np.searchsorted(ts, t) - 12, 0)]) for t in times]
    return {
        "n_ovulations": int(times.size), "cycle_lengths": np.diff(times).tolist(),
        "P4_peak": float(obs["P4"][m].max()), "LH_peak": float(obs["LH"][m].max()),
        "E2_peak": float(obs["E2"][m].max()), "lead_at_ovulation": float(np.mean(lead_at_ov)) if lead_at_ov else 0.0,
        "AFC_mean": float(obs["AFC_per_ovary"][m].mean()),
        "LH_mean": float(obs["LH"][m].mean()), "FSH_mean": float(obs["FSH"][m].mean()),
    }


def letrozole_escalation(p: dict, y0, n_cycles: int = 5, period: float = 30.0) -> tuple[int, int]:
    """Legro-style protocol: start 2.5 mg; raise by 2.5 mg (max 7.5) after a cycle without ovulation."""
    dose = 2.5
    y = y0
    ovulated_cycles = 0
    n_save = int(period * 4) + 1
    for _ in range(n_cycles):
        q = apply_regimen(p, {"letrozole": dose}, period)
        q["let_period"] = period
        ts, ys = solve(ParameterRegistry.to_jax(q), period, y0=y, n_save=n_save, config=CFG)
        P4 = np.asarray(ys[:, IDX["P4"]])
        if not np.all(np.isfinite(P4)):
            break
        ov = ovulation_times(np.asarray(ts), P4, min_separation=8.0).size > 0
        ovulated_cycles += int(ov)
        if not ov:
            dose = min(dose + 2.5, 7.5)
        y = ys[-1]
    return ovulated_cycles, n_cycles


def end_labs(p: dict, regimen: dict, y0, days: float = 182.0) -> dict:
    q = apply_regimen(p, regimen, days)
    qj = ParameterRegistry.to_jax(q)
    ts, ys = solve(qj, days, y0=y0, n_save=int(days * 2) + 1, config=CFG)
    obs = jax.vmap(lambda t, y: observables(t, y, qj))(ts, ys)
    m = np.asarray(ts) >= days - 28
    return {k: float(np.mean(np.asarray(obs[k])[m])) for k in ("SHBG", "FAI", "insulin", "T")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "derived")
    ap.add_argument("--n-trial", type=int, default=40, help="virtual anovulatory PCOS women per trial benchmark")
    ap.add_argument("--n-subtype", type=int, default=12, help="virtual women per subtype for lock-in")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    reg = ParameterRegistry.load()
    base = reg.defaults()
    vp = VirtualPopulation.load(args.data / "vpop_library.parquet")
    labs, params, w = vp.labs, vp.params, vp.weights
    valid = labs["valid"].fillna(False).to_numpy(bool)

    results = [B.healthy_cycle_benchmark(healthy_summary(reg))]
    print("healthy done", round(time.time() - t0), flush=True)
    results.append(B.amh_ordering_benchmark(labs.loc[valid]))
    results.append(B.prevalence_benchmark(labs.loc[valid], w[valid]))

    is_pcos = labs["pcos"].fillna(False).to_numpy(bool)
    anov = np.where(valid & is_pcos & labs["oligo_anovulation"].fillna(False).to_numpy(bool))[0]
    pick = rng.choice(anov, size=min(args.n_trial, anov.size), replace=False) if anov.size else np.array([], int)
    ov_cycles = total_cycles = 0
    deltas = {"SHBG": [], "FAI": [], "insulin": []}
    for i in pick:
        p = patient_params(base, params.iloc[i])
        y0, _ = attractor_state(ParameterRegistry.to_jax(p), 150.0)
        a, b = letrozole_escalation(p, y0)
        ov_cycles += a
        total_cycles += b
        met = end_labs(p, {"metformin": 2000.0}, y0)
        coc = end_labs(p, {"cocp": 1.0}, y0)
        for k in deltas:
            deltas[k].append(met[k] - coc[k])
    print("trials done", round(time.time() - t0), flush=True)
    rate = ov_cycles / total_cycles if total_cycles else float("nan")
    results.append(B.legro_benchmark(rate, int(len(pick))))
    if pick.size:
        results.append(B.melin_benchmark({
            "SHBG_met_minus_cocp": float(np.mean(deltas["SHBG"])),
            "FAI_met_minus_cocp": float(np.mean(deltas["FAI"])),
            "insulin_met_minus_cocp_pmol": float(np.mean(deltas["insulin"]) * 6.0),
            "n_virtual_patients": int(len(pick)),
        }))

    pcos_idx = np.where(valid & is_pcos)[0]
    sub_df = labs.iloc[pcos_idx].copy()
    sub_df["BMI"] = labs.iloc[pcos_idx]["BMI"]
    subtypes = B.assign_subtypes(sub_df)
    p_ref = ParameterRegistry.to_jax(reg.build("healthy"))
    phases = reference_phase_states(p_ref)
    lock_by, n_by, se_by, scores_by = {}, {}, {}, {}
    for st in ("HA", "OB", "SHBG", "LH"):
        members = pcos_idx[(subtypes == st).to_numpy()]
        n_by[st] = int(members.size)
        if members.size == 0:
            continue
        chosen = rng.choice(members, size=min(args.n_subtype, members.size), replace=False)
        scores = [lock_in_score(ParameterRegistry.to_jax(patient_params(base, params.iloc[i])), p_ref,
                                phase_states=phases, n_lambda=5).lock_in for i in chosen]
        lock_by[st] = float(np.mean(scores))
        se_by[st] = float(np.std(scores, ddof=1) / np.sqrt(len(scores))) if len(scores) > 1 else float("nan")
        scores_by[st] = [round(float(x), 4) for x in scores]
        print(f"subtype {st}: n={members.size} lock-in {lock_by[st]:.3f}", flush=True)
    gao = B.gao_benchmark(lock_by, n_by)
    gao.model["standard_error"] = se_by
    gao.model["n_scored"] = {k: len(v) for k, v in scores_by.items()}
    gao.details["scores"] = scores_by
    results.append(gao)

    combo = reg.build("pcos_combined")
    young = lock_in_score(ParameterRegistry.to_jax(combo), p_ref, phase_states=phases).lock_in
    older = lock_in_score(ParameterRegistry.to_jax({**combo, "n_pool": combo["n_pool"] * 0.7}), p_ref,
                          phase_states=phases).lock_in
    results.append(B.age_direction_benchmark(young, older))

    report = {
        "generated": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "seconds": round(time.time() - t0, 1),
        "benchmarks": [r.to_dict() for r in results],
    }
    (args.data / "validation_report.json").write_text(json.dumps(report, indent=1, default=float))
    for r in results:
        flag = "PASS" if r.passed else ("----" if r.passed is None else "FAIL")
        print(f"{flag}  {r.title}: {json.dumps(r.model, default=float)[:200]}")


if __name__ == "__main__":
    main()
