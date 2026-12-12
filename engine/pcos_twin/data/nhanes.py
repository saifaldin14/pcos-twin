"""NHANES August 2021 - August 2023 ingestion for calibration targets.

Files (cycle suffix ``_L``): DEMO, TST (sex steroids, SHBG, AMH, LH, FSH), INS and GLU
(fasting subsample), BMX (anthropometry), RHQ (reproductive health) and RXQ_RX
(prescription medicines, used to exclude hormonal drug users).

NHANES RHQ031 asks whether the participant had *at least one* period in the past
12 months; it does not measure cycle regularity, so PCOS cannot be ascertained in
NHANES. The analytic sample is therefore a reference population of premenopausal,
non-pregnant, non-lactating women aged 20-44 with intact ovaries and no hormonal
medication. Survey weights: WTPH2YR for hormone-only summaries and WTSAF2YR for joint
hormone-metabolic summaries (fasting subsample).
"""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

BASE_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/{name}.xpt"
FILES = ("DEMO_L", "TST_L", "INS_L", "GLU_L", "BMX_L", "RHQ_L", "RXQ_RX_L")

HORMONAL_DRUG_PATTERNS = (
    "ETHINYL", "ESTRADIOL", "ESTROGEN", "LEVONORGESTREL", "NORETHINDRONE", "NORGESTIMATE",
    "DROSPIRENONE", "DESOGESTREL", "ETONOGESTREL", "NORGESTREL", "MEDROXYPROGESTERONE",
    "PROGESTERONE", "SEGESTERONE", "DIENOGEST", "NORELGESTROMIN", "SPIRONOLACTONE",
    "TESTOSTERONE", "LETROZOLE", "CLOMIPHENE", "LEUPROLIDE", "ELAGOLIX", "RELUGOLIX",
    "METFORMIN", "SEMAGLUTIDE", "LIRAGLUTIDE", "TIRZEPATIDE", "DULAGLUTIDE", "EXENATIDE",
)

COLUMNS = {
    "SEQN": "seqn",
    "RIDAGEYR": "age",
    "RIAGENDR": "sex",
    "RIDEXPRG": "pregnant_exam",
    "SDMVSTRA": "strata",
    "SDMVPSU": "psu",
    "WTPH2YR": "w_phleb",
    "WTSAF2YR": "w_fast",
    "LBXTST": "T_ngdl",
    "LBXSHBG": "SHBG",
    "LBXAMH": "AMH",
    "LBXLUH": "LH",
    "LBXFSH": "FSH",
    "LBXEST": "E2",
    "LBXPG4": "P4_ngdl",
    "LBXAND": "A4_ngdl",
    "LBXDHE": "DHEAS",
    "LBXIN": "insulin",
    "LBXGLU": "glucose",
    "BMXWT": "weight",
    "BMXHT": "height_cm",
    "BMXBMI": "BMI",
    "RHQ031": "period_past_12m",
    "RHD143": "pregnant_now",
    "RHQ200": "breastfeeding",
    "RHD280": "hysterectomy",
    "RHQ305": "ovaries_removed",
}

TARGET_VARIABLES = ("T", "SHBG", "free_T", "FAI", "AMH", "LH", "FSH", "LH_FSH_ratio", "E2",
                    "insulin", "glucose", "HOMA_IR", "BMI")


def download(raw_dir: Path, names: Iterable[str] = FILES, force: bool = False) -> list[Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in names:
        dest = raw_dir / f"{name}.xpt"
        if force or not dest.exists():
            req = urllib.request.Request(BASE_URL.format(name=name), headers={"User-Agent": "pcos-twin/0.1"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            if not data.startswith(b"HEADER RECORD"):
                raise RuntimeError(f"{name}: response is not an XPT file")
            dest.write_bytes(data)
        paths.append(dest)
    return paths


def read_xpt(path: Path) -> pd.DataFrame:
    df = pd.read_sas(path, format="xport", encoding="latin-1")
    assert isinstance(df, pd.DataFrame)
    return df


def hormonal_drug_users(rx: pd.DataFrame) -> set[int]:
    names = rx.get("RXDDRUG")
    if names is None:
        return set()
    pattern = "|".join(HORMONAL_DRUG_PATTERNS)
    hit = names.fillna("").str.upper().str.contains(pattern, regex=True)
    return set(rx.loc[hit, "SEQN"].astype(int))


def merge(raw_dir: Path) -> pd.DataFrame:
    frames = {name: read_xpt(raw_dir / f"{name}.xpt") for name in FILES}
    df = frames["DEMO_L"]
    for name in ("TST_L", "INS_L", "GLU_L", "BMX_L", "RHQ_L"):
        right = frames[name]
        dup = [c for c in right.columns if c in df.columns and c != "SEQN"]
        df = df.merge(right.drop(columns=dup), on="SEQN", how="left")
    keep = [c for c in COLUMNS if c in df.columns]
    out = pd.DataFrame(df[keep]).rename(columns={k: COLUMNS[k] for k in keep})
    out["seqn"] = out["seqn"].astype(int)
    out["hormonal_drug"] = out["seqn"].isin(sorted(hormonal_drug_users(frames["RXQ_RX_L"])))
    return derive(out)


def derive(df: pd.DataFrame) -> pd.DataFrame:
    from ..models.shbg import free_testosterone

    df = df.copy()
    df["T"] = df["T_ngdl"] / 100.0
    df["P4"] = df["P4_ngdl"] / 100.0
    df["free_T"] = np.asarray(free_testosterone(df["T"].to_numpy(), df["SHBG"].to_numpy()))
    df["FAI"] = 100.0 * df["T"] * 3.467 / df["SHBG"]
    df["LH_FSH_ratio"] = df["LH"] / df["FSH"]
    df["HOMA_IR"] = df["glucose"] * df["insulin"] / 405.0
    return df


@dataclass(frozen=True)
class SampleDefinition:
    age_min: int = 20
    age_max: int = 44

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        m = (
            (df["sex"] == 2)
            & df["age"].between(self.age_min, self.age_max)
            & (df["period_past_12m"] == 1)
            & (df["pregnant_now"] != 1)
            & (df.get("pregnant_exam", pd.Series(2, index=df.index)) != 1)
            & (df["breastfeeding"] != 1)
            & (df["hysterectomy"] != 1)
            & (df["ovaries_removed"] != 1)
            & (~df["hormonal_drug"])
            & df["T"].notna()
            & df["SHBG"].notna()
            & (df["w_phleb"] > 0)
        )
        return df.loc[m].copy()


def weighted_quantiles(x: np.ndarray, w: np.ndarray, qs: Iterable[float]) -> list[float]:
    m = np.isfinite(x) & np.isfinite(w) & (w > 0)
    x, w = x[m], w[m]
    if x.size == 0:
        return [float("nan") for _ in qs]
    order = np.argsort(x)
    x, w = x[order], w[order]
    cw = (np.cumsum(w) - 0.5 * w) / w.sum()
    return [float(np.interp(q, cw, x)) for q in qs]


def reference_summary(sample: pd.DataFrame) -> dict:
    """Weighted marginal quantiles and log-scale correlations used as calibration targets."""
    qs = (0.05, 0.25, 0.5, 0.75, 0.95)
    out: dict = {"n_phlebotomy": int(len(sample)), "quantiles": {}, "weights": {}}
    fasting_vars = {"insulin", "glucose", "HOMA_IR"}
    for v in TARGET_VARIABLES:
        if v not in sample:
            continue
        wcol = "w_fast" if v in fasting_vars else "w_phleb"
        sub = sample[[v, wcol]].dropna()
        sub = sub[sub[wcol] > 0]
        out["quantiles"][v] = dict(zip([f"q{int(q * 100):02d}" for q in qs],
                                       weighted_quantiles(sub[v].to_numpy(float), sub[wcol].to_numpy(float), qs)))
        out["quantiles"][v]["n"] = int(len(sub))
        out["weights"][v] = wcol
    joint_vars = ["T", "SHBG", "AMH", "LH", "FSH", "insulin", "BMI"]
    fast = sample.dropna(subset=joint_vars + ["w_fast"])
    fast = fast[fast["w_fast"] > 0]
    out["n_fasting_joint"] = int(len(fast))
    if len(fast) > 10:
        logs = np.log(np.clip(np.asarray(fast[joint_vars], dtype=float), 1e-3, None))
        w = np.asarray(fast["w_fast"], dtype=float)
        mu = np.average(logs, axis=0, weights=w)
        cov = np.cov((logs - mu).T, aweights=w)
        sd = np.sqrt(np.diag(cov))
        corr = cov / np.outer(sd, sd)
        out["log_joint"] = {"variables": joint_vars, "mean": mu.tolist(), "sd": sd.tolist(),
                            "corr": corr.tolist()}
    return out


def build_reference(raw_dir: Path, out_dir: Path, download_missing: bool = True) -> dict:
    if download_missing:
        download(raw_dir)
    df = merge(raw_dir)
    sample = SampleDefinition().apply(df)
    out_dir.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(out_dir / "nhanes_2021_2023_women_20_44.parquet", index=False)
    summary = reference_summary(sample)
    summary["source"] = "NHANES August 2021-August 2023 (DEMO_L, TST_L, INS_L, GLU_L, BMX_L, RHQ_L, RXQ_RX_L)"
    summary["sample_definition"] = (
        "Women 20-44 y, at least one period in past 12 months (RHQ031=1), not pregnant or "
        "breastfeeding, no hysterectomy or bilateral oophorectomy, no hormonal or "
        "insulin-sensitising prescription (RXQ_RX), testosterone and SHBG measured."
    )
    (out_dir / "nhanes_reference.json").write_text(json.dumps(summary, indent=1))
    return summary
