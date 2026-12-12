"""Virtual population generation and calibration to NHANES 2021-2023.

1. Sample patient-level parameters from the registry's lognormal priors; take body
   weight and height jointly from the NHANES analytic sample (survey-weighted draw).
2. Simulate each virtual woman to her long-run state and record labs on a random day
   of the following 30 days, matching NHANES single-visit sampling.
3. Reweight the virtual population by survey raking so that, for each calibration
   variable, its weighted distribution over NHANES quantile bins matches the
   survey-weighted NHANES distribution (``raking_weights``). A Gaussian density-ratio
   alternative toward the NHANES log-joint moments is kept in ``calibration_weights``.

Rotterdam features are then scored on the calibrated population. PCOS prevalence and
phenotype structure are outputs, not calibration targets.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import jax
import numpy as np
import pandas as pd

from ..models.coupled import default_initial_state, observables
from ..params.registry import ParameterRegistry
from ..simulate.solver import SolverConfig, solve
from ..stability.cycles import ovulation_times

CALIBRATION_VARS = ("T", "SHBG", "AMH", "LH", "FSH", "insulin", "BMI")
LAB_VARS = ("T", "SHBG", "free_T", "FAI", "AMH", "LH", "FSH", "LH_FSH_ratio", "E2", "P4", "insulin",
            "glucose", "HOMA_IR", "BMI", "AFC_per_ovary")
# Cycle-level summaries (mean and SD of the log over the observation window) used to train
# the identification surrogate.
SUMMARY_VARS = ("T", "SHBG", "free_T", "AMH", "LH", "FSH", "E2", "insulin", "glucose", "AFC_per_ovary")


@dataclass
class VirtualPopulation:
    params: pd.DataFrame  # one row per virtual woman (patient parameters and covariates)
    labs: pd.DataFrame  # labs on a random day plus cycle outcomes
    weights: np.ndarray  # calibration weights (sum to 1)

    def resample(self, n: int, seed: int = 0) -> VirtualPopulation:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(self.labs), size=n, replace=True, p=self.weights)
        return VirtualPopulation(self.params.iloc[idx].reset_index(drop=True),
                                 self.labs.iloc[idx].reset_index(drop=True), np.full(n, 1.0 / n))

    def save(self, path: Path) -> None:
        df = pd.concat([self.params.add_prefix("par_"), self.labs], axis=1)
        df["weight"] = self.weights
        df.to_parquet(path, index=False)

    @classmethod
    def load(cls, path: Path) -> VirtualPopulation:
        df = pd.read_parquet(path)
        pcols = [c for c in df.columns if c.startswith("par_")]
        params = pd.DataFrame({c[4:]: df[c].to_numpy() for c in pcols})
        labs = df.drop(columns=pcols + ["weight"])
        return cls(params, labs, df["weight"].to_numpy())


def sample_parameters(n: int, nhanes: pd.DataFrame | None, seed: int = 0,
                      registry: ParameterRegistry | None = None) -> pd.DataFrame:
    reg = registry or ParameterRegistry.load()
    rng = np.random.default_rng(seed)
    rows = {}
    for name in reg.patient_parameters():
        par = reg.parameters[name]
        rows[name] = par.value * np.exp(par.prior_sd * rng.standard_normal(n))
    if nhanes is not None and len(nhanes):
        body = nhanes.dropna(subset=["weight", "height_cm"])
        w = body["w_phleb"].to_numpy(float)
        idx = rng.choice(len(body), size=n, replace=True, p=w / w.sum())
        rows["W0"] = body["weight"].to_numpy(float)[idx]
        rows["height_m"] = body["height_cm"].to_numpy(float)[idx] / 100.0
    else:
        rows["W0"] = 60.0 * np.exp(0.25 * rng.standard_normal(n))
        rows["height_m"] = 1.63 + 0.07 * rng.standard_normal(n)
    df = pd.DataFrame(rows)
    df["n_pool"] = df["n_pool"].clip(6.0, 58.0)
    return df


def _make_simulator(base: dict, burn_in: float, window: float, config: SolverConfig):
    n_save = int((burn_in + window) * 4) + 1

    def run(p):
        ts, ys = solve(p, burn_in + window, y0=default_initial_state(p), n_save=n_save, config=config)
        obs = jax.vmap(lambda t, y: observables(t, y, p))(ts, ys)
        return ts, obs

    return jax.jit(run)


def simulate_population(params: pd.DataFrame, base: dict | None = None, burn_in: float = 150.0,
                        window: float = 90.0, seed: int = 0,
                        config: SolverConfig = SolverConfig(max_steps=60_000)) -> pd.DataFrame:
    reg = ParameterRegistry.load()
    base = base or reg.defaults()
    sim = _make_simulator(base, burn_in, window, config)
    rng = np.random.default_rng(seed)
    out = []
    for _, row in params.iterrows():
        p = dict(base)
        p.update({k: float(v) for k, v in row.items()})
        ts, obs = sim(ParameterRegistry.to_jax(p))
        ts = np.asarray(ts)
        obs = {k: np.asarray(v) for k, v in obs.items()}
        rec: dict = {}
        if not np.all(np.isfinite(obs["T"])):
            rec["valid"] = False
            out.append(rec)
            continue
        m = ts >= burn_in
        i = int(rng.choice(np.where(m & (ts < burn_in + 30.0))[0]))
        for v in LAB_VARS:
            rec[v] = float(obs[v][i])
        times = ovulation_times(ts, obs["P4"])
        n_ov = int(np.sum(times >= burn_in))
        rec["ovulations_90d"] = n_ov
        rec["ovulatory"] = n_ov >= 2
        rec["oligo_anovulation"] = n_ov <= 1
        for v in SUMMARY_VARS:
            lv = np.log(np.clip(obs[v][m], 1e-3, None))
            rec[f"mlog_{v}"] = float(lv.mean())
            rec[f"slog_{v}"] = float(lv.std())
        rec["mean_AFC"] = float(obs["AFC_per_ovary"][m].mean())
        rec["mean_T"] = float(obs["T"][m].mean())
        rec["mean_AMH"] = float(obs["AMH"][m].mean())
        rec["valid"] = True
        out.append(rec)
    return pd.DataFrame(out)


def _log_matrix(df: pd.DataFrame, cols: tuple[str, ...]) -> np.ndarray:
    return np.log(np.clip(df[list(cols)].to_numpy(float), 1e-3, None))


def calibration_weights(labs: pd.DataFrame, reference: dict, max_ratio: float = 20.0) -> np.ndarray:
    """Gaussian density-ratio weights in log space toward the NHANES log-joint target."""
    joint = reference["log_joint"]
    cols = tuple(joint["variables"])
    mu_t = np.asarray(joint["mean"])
    sd_t = np.asarray(joint["sd"])
    cov_t = np.asarray(joint["corr"]) * np.outer(sd_t, sd_t)
    valid = labs["valid"].fillna(False).to_numpy(bool)
    X = _log_matrix(labs.loc[valid], cols)
    mu_v = X.mean(axis=0)
    cov_v = np.cov(X.T) + 1e-6 * np.eye(len(cols))

    def logpdf(x, mu, cov):
        d = x - mu
        sol = np.linalg.solve(cov, d.T).T
        return -0.5 * np.sum(d * sol, axis=1) - 0.5 * np.linalg.slogdet(cov)[1]

    lr = logpdf(X, mu_t, cov_t) - logpdf(X, mu_v, cov_v)
    lr -= lr.max()
    w = np.exp(lr)
    w = np.minimum(w, max_ratio * w.mean())
    full = np.zeros(len(labs))
    full[valid] = w / w.sum()
    return full


def raking_weights(labs: pd.DataFrame, reference: dict, variables: tuple[str, ...] = CALIBRATION_VARS,
                   iterations: int = 60, cap: float = 25.0) -> np.ndarray:
    """Survey raking: iterative proportional fitting of weights so that, for every calibration
    variable, the weighted share of virtual women in each NHANES quantile bin (<q05, q05-q25,
    q25-q50, q50-q75, q75-q95, >q95) matches the survey-weighted NHANES share."""
    valid = labs["valid"].fillna(False).to_numpy(bool)
    sub = labs.loc[valid]
    targets = np.array([0.05, 0.20, 0.25, 0.25, 0.20, 0.05])
    bins = {}
    for v in variables:
        q = reference["quantiles"][v]
        edges = [q["q05"], q["q25"], q["q50"], q["q75"], q["q95"]]
        bins[v] = np.digitize(sub[v].to_numpy(float), edges)
    w = np.full(len(sub), 1.0 / len(sub))
    for _ in range(iterations):
        for v in variables:
            b = bins[v]
            share = np.bincount(b, weights=w, minlength=6)
            factor = np.where(share > 0, targets / np.maximum(share, 1e-12), 1.0)
            w = w * factor[b]
            w = np.minimum(w, cap / len(sub))
            w = w / w.sum()
    full = np.zeros(len(labs))
    full[valid] = w
    return full


def effective_sample_size(w: np.ndarray) -> float:
    return float(w.sum() ** 2 / np.sum(w ** 2))


def score_rotterdam(labs: pd.DataFrame, reference: dict) -> pd.DataFrame:
    """Rotterdam features. Hyperandrogenism: free T above the NHANES 95th percentile of
    the reference population. PCOM: at least 20 follicles per ovary (Teede 2023)."""
    df = labs.copy()
    ft95 = reference["quantiles"]["free_T"]["q95"]
    df["hyperandrogenism"] = df["free_T"] > ft95
    df["pcom"] = df["mean_AFC"] >= 20.0
    oa, ha, pm = df["oligo_anovulation"], df["hyperandrogenism"], df["pcom"]
    df["pcos"] = (oa.astype(int) + ha.astype(int) + pm.astype(int)) >= 2
    phen = np.full(len(df), "none", dtype=object)
    phen[(ha & oa & pm).to_numpy()] = "A"
    phen[(ha & oa & ~pm).to_numpy()] = "B"
    phen[(ha & ~oa & pm).to_numpy()] = "C"
    phen[(~ha & oa & pm).to_numpy()] = "D"
    df["phenotype"] = phen
    return df


def build_virtual_population(n: int, nhanes_dir: Path, seed: int = 0) -> tuple[VirtualPopulation, dict]:
    reference = json.loads((nhanes_dir / "nhanes_reference.json").read_text())
    nh_path = nhanes_dir / "nhanes_2021_2023_women_20_44.parquet"
    nhanes = pd.read_parquet(nh_path) if nh_path.exists() else None
    params = sample_parameters(n, nhanes, seed)
    labs = simulate_population(params, seed=seed)
    w = raking_weights(labs, reference)
    labs = score_rotterdam(labs, reference)
    vp = VirtualPopulation(params, labs, w)
    return vp, reference
