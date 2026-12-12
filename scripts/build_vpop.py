"""Build the NHANES-calibrated virtual population and train the twin surrogate.

Outputs in data/derived/:
  vpop_library.parquet  prior-predictive library (parameters, labs, cycle summaries)
  vpop_summary.json     calibration fit, emergent Rotterdam prevalence and phenotypes
  surrogate.json        trained identification surrogate
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from pcos_twin.calibrate.vpop import (
    CALIBRATION_VARS,
    VirtualPopulation,
    build_virtual_population,
    effective_sample_size,
)
from pcos_twin.data.nhanes import weighted_quantiles
from pcos_twin.identify.surrogate import train_surrogate

ROOT = Path(__file__).resolve().parents[1]


def quantile_table(vp: VirtualPopulation, reference: dict, weighted: bool) -> dict:
    out = {}
    valid = vp.labs["valid"].fillna(False).to_numpy(bool)
    w = vp.weights if weighted else valid.astype(float)
    for v in CALIBRATION_VARS + ("free_T", "E2", "glucose"):
        x = vp.labs[v].to_numpy(float)
        q = weighted_quantiles(x[valid], w[valid], (0.05, 0.25, 0.5, 0.75, 0.95))
        ref = reference["quantiles"].get(v, {})
        out[v] = {"model": dict(zip(["q05", "q25", "q50", "q75", "q95"], q)),
                  "nhanes": {k: ref.get(k) for k in ["q05", "q25", "q50", "q75", "q95"]}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-n", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "derived")
    ap.add_argument("--epochs", type=int, default=3000)
    args = ap.parse_args()
    t0 = time.time()
    vp, reference = build_virtual_population(args.n, args.data, args.seed)
    vp.save(args.data / "vpop_library.parquet")
    labs = vp.labs
    valid = labs["valid"].fillna(False).to_numpy(bool)
    w = vp.weights
    phen = labs.loc[valid, "phenotype"].value_counts().to_dict()
    wphen = {ph: float(w[valid][labs.loc[valid, "phenotype"].to_numpy() == ph].sum()) for ph in "ABCD"}
    amh = {ph: float(labs.loc[valid & (labs["phenotype"] == ph), "AMH"].median())
           for ph in "ABCD" if (labs.loc[valid, "phenotype"] == ph).sum() > 0}
    summary = {
        "n_simulated": int(len(labs)),
        "n_valid": int(valid.sum()),
        "effective_sample_size": effective_sample_size(w[valid]),
        "prevalence_unweighted": float(labs.loc[valid, "pcos"].mean()),
        "prevalence_weighted": float(np.sum(w[valid] * labs.loc[valid, "pcos"].to_numpy(float))),
        "ovulatory_fraction_weighted": float(np.sum(w[valid] * labs.loc[valid, "ovulatory"].to_numpy(float))),
        "phenotype_counts": {k: int(v) for k, v in phen.items()},
        "phenotype_weighted_share": wphen,
        "median_AMH_by_phenotype": amh,
        "fit_prior": quantile_table(vp, reference, weighted=False),
        "fit_calibrated": quantile_table(vp, reference, weighted=True),
        "hyperandrogenism_threshold_free_T": reference["quantiles"]["free_T"]["q95"],
        "seconds": round(time.time() - t0, 1),
    }
    print(f"simulated {summary['n_valid']}/{summary['n_simulated']} in {summary['seconds']}s; "
          f"ESS {summary['effective_sample_size']:.0f}; prevalence (weighted) {summary['prevalence_weighted']:.3f}")
    sur = train_surrogate(vp.params, labs, epochs=args.epochs, seed=args.seed)
    sur.save(args.data / "surrogate.json")
    summary["surrogate"] = sur.metrics
    (args.data / "vpop_summary.json").write_text(json.dumps(summary, indent=1))
    r2 = sur.metrics["r2_val"]
    print("surrogate R2 (validation):", {k: round(v, 2) for k, v in r2.items() if k.startswith("mlog")})
    print("surrogate ovulatory accuracy:", round(sur.metrics["ovulatory_accuracy_val"], 3))


if __name__ == "__main__":
    main()
