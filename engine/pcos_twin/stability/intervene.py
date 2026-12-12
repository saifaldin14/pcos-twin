"""Minimal-intervention search.

Starting from the patient's own long-run state, each candidate regimen is applied for a
treatment period (default 12 weeks) and then stopped for a follow-up period of the same
length. Two outcomes are scored for every regimen:

* on-treatment response: at least ``min_ovulations`` ovulations during treatment;
* tipping (persistence): sustained ovulatory cycling during follow-up after all drugs
  stop, meaning the regimen moved the state into the ovulatory basin rather than only
  driving ovulation while it was given.

Regimens are combinations of levers at discrete levels, each with a burden score.
Single levers are searched exhaustively, then pairs are formed from all single-lever
levels. The minimal regimen is the lowest-burden regimen meeting each criterion.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, field

import jax
import numpy as np

from ..models.state import IDX
from ..simulate.solver import SolverConfig, solve
from .basin import attractor_state
from .cycles import ovulation_times


@dataclass(frozen=True)
class Lever:
    key: str
    label: str
    param: str
    levels: tuple[float, ...]
    burdens: tuple[float, ...]
    unit: str
    start_param: str | None = None
    stop_param: str | None = None
    persists_after_stop: bool = False


LEVERS: dict[str, Lever] = {
    "lifestyle": Lever("lifestyle", "Lifestyle weight loss", "lifestyle_wl_frac", (0.05, 0.10),
                       (1.0, 2.0), "fraction of body weight", persists_after_stop=True),
    "metformin": Lever("metformin", "Metformin", "met_dose_mg", (1000.0, 2000.0), (1.0, 1.5), "mg/day",
                       "met_start", "met_stop"),
    "inositol": Lever("inositol", "Myo-inositol", "ino_dose_g", (2.0, 4.0), (0.5, 0.75), "g/day",
                      "ino_start", "ino_stop"),
    "letrozole": Lever("letrozole", "Letrozole (5-day courses)", "let_dose_mg", (2.5, 5.0, 7.5),
                       (1.5, 2.0, 2.5), "mg/day", "let_start", "let_stop"),
    "glp1": Lever("glp1", "GLP-1 receptor agonist", "glp_dose_frac", (0.5, 1.0), (2.0, 3.0),
                  "fraction of maintenance dose", "glp_start", "glp_stop"),
    "cocp": Lever("cocp", "Combined oral contraceptive", "coc_on", (1.0,), (1.0,), "on/off",
                  "coc_start", "coc_stop"),
    "gnrh_antagonist": Lever("gnrh_antagonist", "Low-dose GnRH antagonist", "gan_dose_frac", (0.5, 1.0),
                             (2.0, 3.0), "fraction of reference exposure", "gan_start", "gan_stop"),
}


@dataclass
class RegimenResult:
    regimen: dict[str, float]
    burden: float
    on_treatment_ovulations: int
    follow_up_ovulations: int
    responds: bool
    tips: bool
    ovulation_days: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class InterventionSearch:
    baseline_ovulations: int
    treatment_days: float
    follow_up_days: float
    results: list[RegimenResult]
    minimal_response: RegimenResult | None
    minimal_tipping: RegimenResult | None

    def to_dict(self) -> dict:
        return {
            "baseline_ovulations": self.baseline_ovulations,
            "treatment_days": self.treatment_days,
            "follow_up_days": self.follow_up_days,
            "results": [r.to_dict() for r in self.results],
            "minimal_response": self.minimal_response.to_dict() if self.minimal_response else None,
            "minimal_tipping": self.minimal_tipping.to_dict() if self.minimal_tipping else None,
        }


def apply_regimen(p: dict, regimen: dict[str, float], treatment_days: float) -> dict:
    q = dict(p)
    for key, level in regimen.items():
        lever = LEVERS[key]
        q[lever.param] = level
        if lever.start_param:
            q[lever.start_param] = 0.0
        if lever.stop_param:
            q[lever.stop_param] = treatment_days
    return q


def regimen_burden(regimen: dict[str, float]) -> float:
    total = 0.0
    for key, level in regimen.items():
        lever = LEVERS[key]
        total += lever.burdens[lever.levels.index(level)]
    return total


def candidate_regimens(levers: list[str] | None = None, max_combo: int = 2) -> list[dict[str, float]]:
    keys = list(LEVERS) if levers is None else levers
    singles = [{k: lvl} for k in keys for lvl in LEVERS[k].levels]
    out = [dict(r) for r in singles]
    if max_combo >= 2:
        for a, b in itertools.combinations(keys, 2):
            for la in LEVERS[a].levels:
                for lb in LEVERS[b].levels:
                    out.append({a: la, b: lb})
    return out


def evaluate_regimens(p: dict, regimens: list[dict[str, float]], treatment_days: float = 84.0,
                      follow_up_days: float = 84.0, min_ovulations: int = 2,
                      y_start=None, config: SolverConfig = SolverConfig()) -> InterventionSearch:
    if y_start is None:
        y_start, base_n = attractor_state(p)
    else:
        base_n = -1
    horizon = treatment_days + follow_up_days
    n_save = int(horizon * 4) + 1
    ts = np.linspace(0.0, horizon, n_save)

    def run(q):
        return solve(q, horizon, y0=y_start, n_save=n_save, config=config)[1][:, IDX["P4"]]

    run_jit = jax.jit(run)
    results: list[RegimenResult] = []
    for reg in regimens:
        q = apply_regimen(p, reg, treatment_days)
        P4 = np.asarray(run_jit({k: np.asarray(v, dtype=np.float64) for k, v in q.items()}))
        times = ovulation_times(ts, P4) if np.all(np.isfinite(P4)) else np.asarray([])
        on = int(np.sum(times < treatment_days))
        late = times[times >= treatment_days + max(follow_up_days - 60.0, 0.0)]
        results.append(RegimenResult(
            regimen=reg,
            burden=regimen_burden(reg),
            on_treatment_ovulations=on,
            follow_up_ovulations=int(np.sum(times >= treatment_days)),
            responds=on >= min_ovulations,
            tips=late.size >= 2,
            ovulation_days=[round(float(t), 1) for t in times],
        ))
    results.sort(key=lambda r: (r.burden, -r.on_treatment_ovulations))
    resp = next((r for r in results if r.responds), None)
    tip = next((r for r in results if r.tips), None)
    return InterventionSearch(base_n, treatment_days, follow_up_days, results, resp, tip)


def minimal_intervention(p: dict, levers: list[str] | None = None, max_combo: int = 2,
                         treatment_days: float = 84.0, follow_up_days: float = 84.0) -> InterventionSearch:
    return evaluate_regimens(p, candidate_regimens(levers, max_combo), treatment_days, follow_up_days)
