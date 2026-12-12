"""Calibrate the reference twin with CMA-ES (requires the optional `cma` package).

    pip install -e ".[calibration]"
    python scripts/calibrate_reference.py --generations 200 --out data/derived/reference_fit.json

Writes the best parameter set as JSON; copy accepted values into
engine/pcos_twin/params/defaults.yaml. Set XLA_FLAGS to single-thread on small machines.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from pcos_twin.calibrate.reference import FREE, fit_report, total_loss
from pcos_twin.params.registry import ParameterRegistry


def main() -> None:
    import cma

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generations", type=int, default=200)
    ap.add_argument("--popsize", type=int, default=16)
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("data/derived/reference_fit.json"))
    ap.add_argument("--start", type=Path, default=None, help="JSON of starting values (defaults: registry)")
    ap.add_argument("--evaluate-only", action="store_true", help="score the current registry values and exit")
    ap.add_argument("--report", type=Path, default=Path("data/derived/reference_fit_report.json"))
    args = ap.parse_args()
    reg = ParameterRegistry.load()
    base = reg.defaults()
    names = list(FREE)
    lo = np.array([FREE[n][0] for n in names])
    hi = np.array([FREE[n][1] for n in names])

    def to_x(z):
        return lo + (hi - lo) * (np.tanh(z) + 1) / 2

    def values(z):
        return {**base, **dict(zip(names, map(float, to_x(z))))}

    if args.evaluate_only:
        rep = fit_report(base)
        rep["total_loss"] = total_loss(base)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(rep, indent=1))
        for r in rep["targets"]:
            flag = "  " if r["penalty"] < 1.0 else "!!"
            print(f"{flag} {r['feature']:24s} model {r['model']:8.2f}  target {r['target']:7.2f}  ({r['kind']})")
        print(json.dumps(rep["archetypes"], indent=1))
        print(f"reference loss {rep['reference_loss']:.2f}; total loss {rep['total_loss']:.2f}")
        return
    start = {**base, **(json.loads(args.start.read_text()) if args.start else {})}
    x0 = np.array([np.clip(start[n], lo[i], hi[i]) for i, n in enumerate(names)])
    z0 = np.arctanh(np.clip(2 * (x0 - lo) / (hi - lo) - 1, -0.999, 0.999))
    es = cma.CMAEvolutionStrategy(z0, args.sigma, {"popsize": args.popsize, "seed": args.seed, "verbose": -9})
    best = (float("inf"), z0)
    t0 = time.time()
    for g in range(1, args.generations + 1):
        Z = es.ask()
        L = [total_loss(values(z)) for z in Z]
        es.tell(Z, L)
        i = int(np.argmin(L))
        if L[i] < best[0]:
            best = (L[i], Z[i])
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps({n: float(v) for n, v in zip(names, to_x(best[1]))}, indent=1))
        if g % 5 == 0:
            print(f"generation {g} [{time.time() - t0:.0f}s] best {best[0]:.3f}", flush=True)
        if es.stop():
            break
    print("best loss", best[0])


if __name__ == "__main__":
    main()
