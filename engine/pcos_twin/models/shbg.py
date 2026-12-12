"""Hepatic SHBG synthesis and mass-action free testosterone.

SHBG synthesis is suppressed by insulin and stimulated by oestrogens (including the
ethinylestradiol of a combined oral contraceptive). Clearance uses a first-order
half-life prior that is re-estimated during calibration. Free testosterone follows
the Vermeulen mass-action solution with fixed albumin.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax.typing import ArrayLike

from .switches import hill, hill_down

NG_ML_T_TO_NMOL_L = 3.467
KA_SHBG = 1.0e9  # L/mol
KA_ALB = 3.6e4  # L/mol
ALBUMIN_MOL_L = 43.0 / 69_000.0  # 43 g/L


def shbg_synthesis(p: dict, insulin: jnp.ndarray, E2: jnp.ndarray, free_T_pg: jnp.ndarray,
                   eff_coc: jnp.ndarray) -> jnp.ndarray:
    ins = hill_down(insulin, p["K_I_SHBG"], p["n_I_SHBG"])
    est = 1.0 + p["e_E2_SHBG"] * hill(E2, p["K_E2_SHBG"], 1.0)
    andr = 1.0 / (1.0 + free_T_pg / p["K_FT_SHBG"])
    coc = 1.0 + p["Emax_coc_SHBG"] * eff_coc
    return p["SHBG_max"] * ins * est * andr * coc


def dSHBG_dt(p: dict, shbg: jnp.ndarray, synthesis: jnp.ndarray) -> jnp.ndarray:
    k = jnp.log(2.0) / p["t_half_SHBG"]
    return k * (synthesis - shbg)


def free_testosterone(T_ng_ml: ArrayLike, shbg_nmol_l: ArrayLike) -> jnp.ndarray:
    """Free testosterone in pg/mL (Vermeulen 1999 mass-action solution)."""
    tt = jnp.maximum(T_ng_ml, 0.0) * NG_ML_T_TO_NMOL_L * 1e-9
    sh = jnp.maximum(shbg_nmol_l, 0.0) * 1e-9
    n = 1.0 + KA_ALB * ALBUMIN_MOL_L
    a = n * KA_SHBG
    b = n + KA_SHBG * (sh - tt)
    ft = (-b + jnp.sqrt(b * b + 4.0 * a * tt)) / (2.0 * a)
    return ft * 288.4e9  # mol/L -> pg/mL


def free_androgen_index(T_ng_ml: ArrayLike, shbg_nmol_l: ArrayLike) -> jnp.ndarray:
    return 100.0 * jnp.asarray(T_ng_ml) * NG_ML_T_TO_NMOL_L / jnp.maximum(jnp.asarray(shbg_nmol_l), 1e-3)
