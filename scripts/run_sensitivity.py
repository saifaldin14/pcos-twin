"""Sobol global sensitivity of cycle-level outputs to patient parameters.

Writes data/derived/sensitivity.json. Cost: n_base * (2D + 2) simulations.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from pcos_twin.sensitivity.sobol import run_sobol

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-base", type=int, default=32)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "derived" / "sensitivity.json")
    args = ap.parse_args()
    t0 = time.time()
    res = run_sobol(args.n_base)
    res["seconds"] = round(time.time() - t0, 1)
    args.out.write_text(json.dumps(res, indent=1))
    for out, idx in res["indices"].items():
        if idx is None:
            continue
        top = sorted(idx["ST"].items(), key=lambda kv: -kv[1])[:3]
        print(f"{out:16s} " + ", ".join(f"{k} ST={v:.2f}" for k, v in top))


if __name__ == "__main__":
    main()
