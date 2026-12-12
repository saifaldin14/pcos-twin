"""Calibration of the reference (healthy) twin and of the PCOS defect gains.

The reference twin is tuned so that a 240-day simulation (first 80 days discarded)
reproduces reference ovulatory-cycle physiology listed in ``TARGETS``, including a
recruited cohort of several follicles per wave from which one is selected. PCOS
archetype constraints anchor the direction and size of the defects: the neuroendocrine
archetype reaches about 0.9-1 pulse per hour with raised LH:FSH (Cotellessa 2026); the
combined archetype is anovulatory with follicles arrested below 12 mm and at least 20
follicles per ovary (Teede 2023), and remains inducible, with at least one ovulation in
12 weeks of letrozole 5 mg courses. The last constraint is qualitative; the per-cycle
ovulation rate across the heterogeneous virtual population (Legro 2014) is not fitted.

The objective is a sum of squared scaled deviations; one-sided targets penalise only
violations. Free parameters and bounds are in ``FREE``. The optimiser (CMA-ES) lives in
scripts/calibrate_reference.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import numpy as np

from ..models.state import FOLLICLE_SLICE, IDX
from ..params.registry import ParameterRegistry
from ..simulate.solver import SolverConfig, observe, solve


@dataclass(frozen=True)
class Target:
    feature: str
    value: float
    scale: float
    kind: str = "two-sided"  # two-sided | at-least | at-most
    note: str = ""


TARGETS: tuple[Target, ...] = (
    Target("cycle_length", 28.0, 1.5, note="mean cycle length (days)"),
    Target("cycle_length_sd", 0.0, 1.0, "at-most", "regular cycles"),
    Target("luteal_P4_peak", 12.0, 3.0, note="mid-luteal progesterone (ng/mL)"),
    Target("LH_surge_peak", 50.0, 20.0, note="LH surge (IU/L)"),
    Target("E2_preovulatory_peak", 260.0, 50.0, note="pre-ovulatory oestradiol (pg/mL)"),
    Target("ovulated_mass", 1.3, 0.15, note="one follicle ovulated per cycle (model units)"),
    Target("lead_follicle", 19.5, 1.0, note="dominant follicle diameter before ovulation (mm)"),
    Target("second_follicle", 11.0, 1.0, "at-most", "no co-dominant follicle (mm)"),
    Target("cohort_5mm", 6.0, 2.0, note="follicles (both ovaries) reaching 5 mm per wave"),
    Target("FSH_intercycle_peak", 8.0, 2.0, note="luteal-follicular FSH rise (IU/L)"),
    Target("LH_floor", 2.0, 0.5, "at-least", "luteal LH does not collapse (IU/L)"),
    Target("luteal_length", 12.5, 1.0, note="days with P4 above 3 ng/mL"),
    Target("growth_10_18mm", 5.0, 0.7, "at-least", "days for the dominant follicle to grow 10 to 18 mm"),
    Target("surge_generator_floor", 0.03, 0.02, "at-most", "surge generator quiet between surges"),
    Target("T_mean", 0.33, 0.08, note="total testosterone (ng/mL)"),
    Target("AMH_mean", 3.0, 0.8, note="AMH (ng/mL)"),
    Target("SHBG_mean", 60.0, 12.0, note="SHBG (nmol/L)"),
    Target("pulse_freq_max", 0.85, 0.15, note="late-follicular pulse frequency (per hour)"),
    Target("pulse_freq_min", 0.3, 0.15, note="mid-luteal pulse frequency (per hour)"),
    Target("AFC_mean", 11.0, 3.0, note="follicles 2-9 mm per ovary"),
    Target("LH_mean", 6.5, 1.5, note="cycle-mean LH (IU/L), NHANES median 6.8"),
    Target("FSH_mean", 5.5, 1.0, note="cycle-mean FSH (IU/L), NHANES median 5.5"),
)

NEURO_ARCHETYPE = {"fb_gain": 0.35}
COMBINED_ARCHETYPE = {"fb_gain": 0.6, "theca_activity": 1.6, "n_pool": 40.0, "S_I": 0.4, "W0": 80.0,
                      "gamma_ins_theca": 0.5}

FREE: dict[str, tuple[float, float]] = {
    "theta_FSH": (1, 9), "theta_spread": (0.1, 1.2), "a_arrest": (0.5, 4.0), "K_AMH_arom": (3, 20), "phi_select": (0.3, 0.95), "s_select": (5, 11),
    "g_small": (0.03, 0.6), "r_grow": (1.5, 7), "K_Z": (0.1, 0.6), "k_Z_off": (0.1, 1.0), "k_R_on": (0.1, 2.0),
    "c_surge_LH": (10, 150), "s_ov": (13, 18), "K_f_LH": (0.3, 1.5), "K_f_FSH": (0.4, 2.0), "K_FT_fb": (3, 30),
    "K_arrest": (1.5, 5), "amh_androgen": (0, 2), "e_fol": (2, 30), "E2_surge": (170, 320),
    "z_basal": (0.002, 0.2), "Ki_E2_FSH": (20, 300), "Ki_Inh_FSH": (15, 250), "i_B": (5, 60), "i_A": (3, 60),
    "K_LH_fol": (1, 12), "v_FSH": (30, 200), "Ki_P4_FSH": (0.2, 5), "K_P4_fol": (1, 12), "p_CL": (8, 30),
    "luteal_span": (9, 14), "k_lut": (0.1, 5), "K_LH_ov": (25, 90), "k_R_off": (0.05, 0.25),
    "K_P4_f": (0.3, 2.5), "v0_LH": (5, 120), "t_theca": (0.25, 1.5), "Ki_P4_LH": (1, 50), "k_clear_LH": (2, 20),
}

T_END = 240.0
N_SAVE = 961
CONFIG = SolverConfig(max_steps=40_000)


def _run(p):
    ts, ys = solve(p, T_END, n_save=N_SAVE, config=CONFIG)
    return ts, ys, observe(ts, ys, p)


simulate = jax.jit(_run)


def features(ts, ys, ob, t_from: float = 80.0, n_pool: float = 24.0) -> dict | None:
    ts = np.asarray(ts)
    ys = np.asarray(ys)
    ob = {k: np.asarray(v) for k, v in ob.items()}
    if not np.all(np.isfinite(ys)):
        return None
    LH = ob["LH"]
    m = ts >= t_from
    peaks: list[int] = []
    for i in range(1, len(ts) - 1):
        if ts[i] >= t_from and LH[i] > 25 and LH[i] >= LH[i - 1] and LH[i] > LH[i + 1] and (
                not peaks or ts[i] - ts[peaks[-1]] > 10):
            peaks.append(i)
    s = ys[:, FOLLICLE_SLICE]
    in_pool = np.arange(s.shape[1]) < round(n_pool)
    dt = ts[1] - ts[0]
    cycles = []
    for a, b in zip(peaks[:-1], peaks[1:]):
        seg = slice(a, b)
        lead = np.sort(s[max(a - 4, 0)])[::-1]
        ld = ob["lead_follicle_mm"][a:b + 1]
        grow = 0.0
        i18 = np.where(ld >= 18)[0]
        if i18.size:
            j = k = int(i18[-1])
            while k > 0 and ld[k] >= 10:
                k -= 1
            grow = float(ts[a + j] - ts[a + k])
        cycles.append({
            "cycle_length": ts[b] - ts[a], "luteal_P4_peak": ob["P4"][seg].max(), "LH_surge_peak": LH[a],
            "E2_preovulatory_peak": ob["E2"][max(a - 8, 0):a + 1].max(),
            "ovulated_mass": ob["ovulations"][min(a + 8, len(ts) - 1)] - ob["ovulations"][max(a - 8, 0)],
            "lead_follicle": lead[0], "second_follicle": lead[1], "FSH_intercycle_peak": ob["FSH"][seg].max(),
            "LH_floor": LH[seg].min(), "luteal_length": float(np.sum(ob["P4"][seg] > 3.0)) * dt,
            "growth_10_18mm": grow, "surge_generator_floor": float(np.min(ys[a:b + 1, IDX["Zs"]])),
            "cohort_5mm": float(np.sum(in_pool & (s[a:b + 1].max(axis=0) >= 5.0))),
        })
    up = np.r_[False, (ob["P4"][1:] >= 3) & (ob["P4"][:-1] < 3)]
    return {
        "cycles": cycles,
        "T_mean": ob["T"][m].mean(), "AMH_mean": ob["AMH"][m].mean(), "SHBG_mean": ob["SHBG"][m].mean(),
        "pulse_freq_max": ob["pulse_freq"][m].max(), "pulse_freq_min": ob["pulse_freq"][m].min(),
        "pulse_freq_mean": ob["pulse_freq"][m].mean(), "AFC_mean": ob["AFC_per_ovary"][m].mean(),
        "LH_mean": ob["LH"][m].mean(), "FSH_mean": ob["FSH"][m].mean(),
        "ovulations_last_90d": int(np.sum((ts >= T_END - 90) & up)),
        "lead_max_last_90d": float(s[ts >= T_END - 90][:, in_pool].max()),
    }


def _penalty(value: float, t: Target) -> float:
    d = (value - t.value) / t.scale
    if t.kind == "at-least":
        d = min(d, 0.0)
    elif t.kind == "at-most":
        d = max(d, 0.0)
    return d * d


def reference_loss(F: dict | None) -> float:
    if F is None:
        return 1e4
    cyc = F["cycles"]
    if len(cyc) < 3:
        return 500.0 - 50.0 * len(cyc)
    total = 0.0
    for t in TARGETS:
        if t.feature == "cycle_length_sd":
            v = float(np.std([c["cycle_length"] for c in cyc]))
        elif t.feature in cyc[0]:
            v = float(np.mean([c[t.feature] for c in cyc]))
        else:
            v = float(F[t.feature])
        total += _penalty(v, t)
    return total


def _letrozole_ovulations(values: dict) -> int:
    from ..stability.cycles import ovulation_times
    from ..stability.intervene import apply_regimen

    p = ParameterRegistry.to_jax(values)
    ts, ys, _ = simulate(p)
    q = ParameterRegistry.to_jax(apply_regimen(values, {"letrozole": 5.0}, 84.0))
    ts2, ys2 = solve(q, 84.0, y0=ys[-1], n_save=337, config=CONFIG)
    P4 = np.asarray(ys2[:, IDX["P4"]])
    return int(ovulation_times(np.asarray(ts2), P4).size) if np.all(np.isfinite(P4)) else 0


def archetype_loss(values: dict, F_ref: dict) -> float:
    total = 0.0
    neuro = {**values, **NEURO_ARCHETYPE}
    combo = {**values, **COMBINED_ARCHETYPE}
    Fn = features(*simulate(ParameterRegistry.to_jax(neuro)), n_pool=neuro["n_pool"])
    Fc = features(*simulate(ParameterRegistry.to_jax(combo)), n_pool=combo["n_pool"])
    if Fn is None or Fc is None:
        return 200.0
    ratio_ref = F_ref["LH_mean"] / F_ref["FSH_mean"]
    total += (max(0.9 - Fn["pulse_freq_mean"], 0.0) / 0.05) ** 2
    total += (max(2.0 - (Fn["LH_mean"] / Fn["FSH_mean"]) / ratio_ref, 0.0) / 0.3) ** 2
    total += (Fc["ovulations_last_90d"] / 0.5) ** 2
    total += (max(20.0 - Fc["AFC_mean"], 0.0) / 2.0) ** 2
    total += ((Fc["T_mean"] - 0.7) / 0.12) ** 2 + ((Fc["AMH_mean"] - 8.0) / 1.5) ** 2
    total += (max(2.0 - Fc["LH_mean"] / Fc["FSH_mean"], 0.0) / 0.3) ** 2
    total += (max(Fc["lead_max_last_90d"] - 12.0, 0.0) / 2.0) ** 2
    if total < 25.0:
        total += 4.0 * max(1 - _letrozole_ovulations(combo), 0)
    else:
        total += 4.0
    return total


def total_loss(values: dict) -> float:
    try:
        F = features(*simulate(ParameterRegistry.to_jax(values)), n_pool=values["n_pool"])
        L = reference_loss(F)
        if F is None or L > 60:
            return L + 100.0
        return L + archetype_loss(values, F)
    except Exception:  # noqa: BLE001 - failed integrations are scored as infeasible
        return 1e4


def fit_report(values: dict) -> dict:
    """Per-target model values and penalties for the given parameter set."""
    F = features(*simulate(ParameterRegistry.to_jax(values)), n_pool=values["n_pool"])
    if F is None or not F["cycles"]:
        return {"reference_loss": reference_loss(F), "targets": [], "archetypes": {}}
    cyc = F["cycles"]
    rows = []
    for t in TARGETS:
        if t.feature == "cycle_length_sd":
            v = float(np.std([c["cycle_length"] for c in cyc]))
        elif t.feature in cyc[0]:
            v = float(np.mean([c[t.feature] for c in cyc]))
        else:
            v = float(F[t.feature])
        rows.append({"feature": t.feature, "note": t.note, "kind": t.kind, "target": t.value, "scale": t.scale,
                     "model": v, "penalty": _penalty(v, t)})
    arch = {}
    for name, over in (("neuroendocrine", NEURO_ARCHETYPE), ("combined", COMBINED_ARCHETYPE)):
        vals = {**values, **over}
        Fa = features(*simulate(ParameterRegistry.to_jax(vals)), n_pool=vals["n_pool"])
        if Fa is None:
            arch[name] = None
            continue
        arch[name] = {
            "pulse_freq_mean": float(Fa["pulse_freq_mean"]), "LH_FSH_ratio": float(Fa["LH_mean"] / Fa["FSH_mean"]),
            "ovulations_last_90d": int(Fa["ovulations_last_90d"]), "AFC_mean": float(Fa["AFC_mean"]),
            "T_mean": float(Fa["T_mean"]), "AMH_mean": float(Fa["AMH_mean"]),
            "lead_max_last_90d": float(Fa["lead_max_last_90d"]),
        }
    arch["combined_letrozole_ovulations"] = _letrozole_ovulations({**values, **COMBINED_ARCHETYPE})
    return {"reference_loss": reference_loss(F), "n_cycles": len(cyc),
            "reference_LH_FSH_ratio": float(F["LH_mean"] / F["FSH_mean"]), "targets": rows, "archetypes": arch}
