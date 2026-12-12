"""Validation benchmarks.

Each benchmark records its source, the empirical target, the model result, the pass
rule and the outcome. None of these quantities is used in calibration: the healthy
reference is tuned to reference-cycle physiology, the population to NHANES hormone
distributions, and everything below is compared out of sample.

Sources (full citations in the literature review's references.bib):
  legro2014            per-cycle ovulation on letrozole 834/1352 (61.7%)
  melin2024            metformin vs COCP differences in SHBG, FAI and insulin
  schwenckcarvalho2026 AMH by Rotterdam phenotype A 11.49 > D 8.97 ~ C 7.98 > B 6.25 ng/mL
  gao2025              share still meeting Rotterdam criteria after 6.5 years:
                       LH-PCOS 74.8%, HA-PCOS 67.2%, SHBG-PCOS 52.8%, OB-PCOS 50.9%
  teede2023            PCOM >= 20 follicles per ovary; prevalence context
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

GAO_PERSISTENCE = {"LH": 74.8, "HA": 67.2, "SHBG": 52.8, "OB": 50.9}
AMH_BY_PHENOTYPE = {"A": 11.49, "D": 8.97, "C": 7.98, "B": 6.25}
LEGRO_LETROZOLE_OVULATION = 834 / 1352
MELIN_MET_VS_COCP = {"SHBG_nmol_L": -118.61, "FAI": 7.08, "insulin_pmol_L": -27.12}


@dataclass
class Benchmark:
    key: str
    title: str
    source: str
    target: str
    model: dict
    rule: str
    passed: bool | None
    kind: str = "quantitative"  # quantitative | ordinal | directional
    notes: str = ""
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def healthy_cycle_benchmark(summary: dict) -> Benchmark:
    lengths = summary["cycle_lengths"]
    mean_len = float(np.mean(lengths)) if lengths else float("nan")
    checks = {
        "cycle_length_25_32": 25.0 <= mean_len <= 32.0,
        "one_ovulation_per_cycle": summary["n_ovulations"] >= 4,
        "luteal_P4_peak_ge_8": summary["P4_peak"] >= 8.0,
        "LH_surge_peak_ge_25": summary["LH_peak"] >= 25.0,
        "E2_peak_150_400": 150.0 <= summary["E2_peak"] <= 400.0,
        "lead_follicle_16_25": 16.0 <= summary["lead_at_ovulation"] <= 25.0,
        "AFC_below_PCOM": summary["AFC_mean"] < 20.0,
    }
    return Benchmark(
        key="healthy_cycle", title="Healthy reference cycle", source="reference physiology; teede2023",
        target="28-day ovulatory cycle with LH surge, luteal P4 > 8 ng/mL, single dominant follicle",
        model={"mean_cycle_length": mean_len, **{k: summary[k] for k in summary if k != "cycle_lengths"}},
        rule="all component checks pass", passed=all(checks.values()), details=checks)


def amh_ordering_benchmark(df: pd.DataFrame) -> Benchmark:
    phen = df["phenotype"].to_numpy()
    amh = df["AMH"].to_numpy(float)
    counts = {ph: int(np.sum(phen == ph)) for ph in "ABCD"}
    med = {ph: float(np.median(amh[phen == ph])) for ph in "ABCD" if counts[ph] >= 5}
    ok = None
    if all(ph in med for ph in "ABCD"):
        ok = med["A"] > max(med["C"], med["D"]) and min(med["C"], med["D"]) > med["B"]
    return Benchmark(
        key="amh_phenotype_order", title="AMH ordering across Rotterdam phenotypes",
        source="schwenckcarvalho2026", target="A > D ~ C > B (11.49, 8.97, 7.98, 6.25 ng/mL)",
        model={"median_AMH": med, "n": counts}, rule="A > max(C, D) and min(C, D) > B",
        passed=ok, kind="ordinal",
        notes="Phenotypes with fewer than 5 virtual women are not scored." if ok is None else "")


def prevalence_benchmark(df: pd.DataFrame, weights: np.ndarray | None = None) -> Benchmark:
    w = np.full(len(df), 1.0 / len(df)) if weights is None else weights / weights.sum()
    prev = float(np.sum(w * df["pcos"].to_numpy(float)))
    return Benchmark(
        key="pcos_prevalence", title="Emergent Rotterdam PCOS prevalence", source="gao2025; teede2023",
        target="about 11-13% of reproductive-age women", model={"prevalence": prev},
        rule="6% <= prevalence <= 20%", passed=0.06 <= prev <= 0.20,
        notes="Prevalence is not a calibration target; NHANES women with no period in 12 months are excluded "
              "from the reference sample, which biases the comparison downward.")


def legro_benchmark(per_cycle_rate: float, n: int) -> Benchmark:
    return Benchmark(
        key="legro2014_letrozole", title="Per-cycle ovulation on letrozole in anovulatory PCOS",
        source="legro2014", target=f"{LEGRO_LETROZOLE_OVULATION:.1%} (834/1352 cycles)",
        model={"per_cycle_ovulation": per_cycle_rate, "n_virtual_patients": n},
        rule="within 15 percentage points of 61.7%", passed=abs(per_cycle_rate - LEGRO_LETROZOLE_OVULATION) <= 0.15)


def melin_benchmark(delta: dict) -> Benchmark:
    ok = (delta["SHBG_met_minus_cocp"] < -40.0 and delta["FAI_met_minus_cocp"] > 1.0
          and delta["insulin_met_minus_cocp_pmol"] < 0.0)
    return Benchmark(
        key="melin2024_met_vs_cocp", title="Metformin versus combined oral contraceptive",
        source="melin2024",
        target="metformin minus COCP: SHBG -118.61 nmol/L, FAI +7.08, insulin -27.12 pmol/L",
        model=delta, rule="SHBG difference < -40, FAI difference > +1, insulin difference < 0",
        passed=ok, kind="directional")


def gao_benchmark(lock_in_by_subtype: dict[str, float], n_by_subtype: dict[str, int]) -> Benchmark:
    keys = [k for k in GAO_PERSISTENCE if k in lock_in_by_subtype]
    rho = None
    ok = None
    if len(keys) == 4:
        a = pd.Series([lock_in_by_subtype[k] for k in keys]).rank()
        b = pd.Series([GAO_PERSISTENCE[k] for k in keys]).rank()
        rho = float(np.corrcoef(a, b)[0, 1])
        top = max(keys, key=lambda k: lock_in_by_subtype[k])
        ok = rho >= 0.6 and top in ("LH", "HA")
    return Benchmark(
        key="gao2025_subtype_persistence", title="Lock-in by data-driven subtype versus 6.5-year persistence",
        source="gao2025", target="persistence LH 74.8% > HA 67.2% > SHBG 52.8% > OB 50.9%",
        model={"mean_lock_in": lock_in_by_subtype, "n": n_by_subtype, "spearman_rho": rho},
        rule="Spearman rho >= 0.6 and the highest lock-in in LH-PCOS or HA-PCOS", passed=ok, kind="ordinal",
        notes="Subtypes are assigned by a nearest-signature rule on standardised labs, not by the published "
              "ridge equations, which were not available as coefficients.")


def age_direction_benchmark(lock_young: float, lock_old: float) -> Benchmark:
    return Benchmark(
        key="vankeizerswaard2022_ageing", title="Follicle-pool decline lowers lock-in",
        source="vankeizerswaard2022",
        target="phenotype A becomes less prevalent and cycles more regular with age",
        model={"lock_in_baseline": lock_young, "lock_in_pool_minus_30pct": lock_old},
        rule="lock-in decreases when the recruitable pool falls by 30%", passed=lock_old < lock_young,
        kind="directional", notes="Ageing is represented only by pool size; other age effects are not modelled.")


def assign_subtypes(df: pd.DataFrame) -> pd.Series:
    """Nearest-signature assignment of PCOS virtual women to the four Gao subtypes.

    z-scores are computed within the PCOS group on log scale. Signatures follow the
    defining features reported by Gao 2025: HA (testosterone), OB (BMI and insulin),
    SHBG (high SHBG), LH (LH and AMH).
    """
    cols = {"T": "T", "BMI": "BMI", "insulin": "insulin", "SHBG": "SHBG", "LH": "LH", "AMH": "AMH"}
    z = pd.DataFrame({k: np.log(df[v].clip(lower=1e-3)) for k, v in cols.items()})
    z = (z - z.mean()) / z.std(ddof=0).replace(0, 1)
    score = pd.DataFrame({
        "HA": z["T"],
        "OB": 0.5 * (z["BMI"] + z["insulin"]),
        "SHBG": z["SHBG"],
        "LH": 0.5 * (z["LH"] + z["AMH"]),
    })
    return score.idxmax(axis=1)
