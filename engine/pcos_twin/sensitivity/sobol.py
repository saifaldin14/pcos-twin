"""Global sensitivity analysis (Sobol indices) over patient-level parameters.

Inputs are the identifiable patient parameters, varied on log scale within +/-2 prior SDs
around the reference twin. Outputs are cycle-level quantities after burn-in: number of
ovulations in 90 days, mean total and free testosterone, SHBG, AMH, follicles per ovary
and fasting insulin. Saltelli sampling with N base samples costs N * (2D + 2) runs.
"""

from __future__ import annotations

import numpy as np
from SALib.analyze import sobol
from SALib.sample import sobol as sobol_sample

from ..calibrate.vpop import simulate_population
from ..params.registry import ParameterRegistry

OUTPUTS = ("ovulations_90d", "mean_T", "free_T", "SHBG", "mean_AMH", "mean_AFC", "insulin")


def problem(registry: ParameterRegistry | None = None, width_sd: float = 2.0) -> dict:
    reg = registry or ParameterRegistry.load()
    names = reg.patient_parameters()
    bounds = []
    for n in names:
        par = reg.parameters[n]
        c = np.log(par.value)
        bounds.append([c - width_sd * par.prior_sd, c + width_sd * par.prior_sd])
    return {"num_vars": len(names), "names": names, "bounds": bounds}


def run_sobol(n_base: int = 64, seed: int = 0, base: dict | None = None) -> dict:
    prob = problem()
    X = sobol_sample.sample(prob, n_base, calc_second_order=False, seed=seed)
    import pandas as pd

    params = pd.DataFrame(np.exp(X), columns=prob["names"])
    labs = simulate_population(params, base=base, seed=seed)
    result: dict = {"names": prob["names"], "n_runs": int(len(X)), "n_base": n_base, "indices": {}}
    for out in OUTPUTS:
        y = labs[out].astype(float).to_numpy() if out in labs else None
        if y is None:
            continue
        y = np.where(np.isfinite(y), y, np.nanmedian(y))
        if np.std(y) < 1e-12:
            result["indices"][out] = None
            continue
        Si = sobol.analyze(prob, y, calc_second_order=False, seed=seed)
        result["indices"][out] = {
            "S1": dict(zip(prob["names"], np.round(Si["S1"], 4).tolist())),
            "ST": dict(zip(prob["names"], np.round(Si["ST"], 4).tolist())),
            "ST_conf": dict(zip(prob["names"], np.round(Si["ST_conf"], 4).tolist())),
        }
    return result
