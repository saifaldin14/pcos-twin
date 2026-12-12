"""Pharmacokinetic/pharmacodynamic inputs for the intervention levers.

Doses enter as smooth daily-average infusions so the coupled system stays an ODE
with a differentiable right-hand side. Each drug has one exposure or effect state.
Effects are normalised so that the reference dose at steady state gives an effect
of about 1 (for Emax-type effects the fraction of maximum).
"""

from __future__ import annotations

import jax.numpy as jnp

from .switches import hill, periodic_window, window

LN2 = 0.6931471805599453


def drug_inputs(p: dict, t: jnp.ndarray) -> dict[str, jnp.ndarray]:
    met = p["met_dose_mg"] / 2000.0 * window(t, p["met_start"], p["met_stop"])
    let_cycle = periodic_window(t - p["let_start"], p["let_period"], p["let_day_first"],
                                p["let_day_first"] + p["let_days"], 0.05)
    let = p["let_dose_mg"] * let_cycle * window(t, p["let_start"], p["let_stop"])
    glp = p["glp_dose_frac"] * window(t, p["glp_start"], p["glp_stop"])
    ino = p["ino_dose_g"] / 4.0 * window(t, p["ino_start"], p["ino_stop"])
    # Ovarian suppression by a combined oral contraceptive persists through the 7-day
    # hormone-free interval, so the effect input is held on for the whole treatment period.
    coc = p["coc_on"] * window(t, p["coc_start"], p["coc_stop"])
    gan = p["gan_dose_frac"] * window(t, p["gan_start"], p["gan_stop"])
    return {"met": met, "let": let, "glp": glp, "ino": ino, "coc": coc, "gan": gan}


def drug_derivatives(p: dict, u: dict[str, jnp.ndarray], D: dict[str, jnp.ndarray]) -> dict[str, jnp.ndarray]:
    return {
        "D_met": p["k_met"] * (u["met"] - D["D_met"]),
        "D_let": u["let"] - (LN2 / p["t_half_let"]) * D["D_let"],
        "D_glp": (LN2 / p["t_half_glp"]) * (u["glp"] - D["D_glp"]),
        "D_ino": p["k_ino"] * (u["ino"] - D["D_ino"]),
        "D_coc": p["k_coc"] * (u["coc"] - D["D_coc"]),
        "D_gan": p["k_gan"] * (u["gan"] - D["D_gan"]),
    }


def drug_effects(p: dict, D: dict[str, jnp.ndarray]) -> dict[str, jnp.ndarray]:
    def emax_norm(x, ec50):
        x = jnp.maximum(x, 0.0)
        return x * (1.0 + ec50) / (ec50 + x)

    return {
        "met": emax_norm(D["D_met"], p["EC50_met"]),
        "let": hill(D["D_let"], p["IC50_let"], 1.5),
        "glp": emax_norm(D["D_glp"], p["EC50_glp"]),
        "ino": emax_norm(D["D_ino"], p["EC50_ino"]),
        "coc": jnp.clip(D["D_coc"], 0.0, 1.0),
        "gan": emax_norm(D["D_gan"], p["EC50_gan"]),
    }
