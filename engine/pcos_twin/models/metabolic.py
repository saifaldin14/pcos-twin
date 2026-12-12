"""Metabolic module: fasting glucose-insulin steady state and body-weight dynamics.

Fasting glucose G (mg/dL) and insulin I (uU/mL) solve the steady state of a
Topp-type balance, R0 = (E_G0 + S_I * I) * G with I = beta * (G / G_ref)^p_beta,
by a fixed number of Newton iterations so the solution stays differentiable.
Insulin sensitivity S_I scales with weight and with insulin-sensitising drugs.
"""

from __future__ import annotations

import jax.numpy as jnp

G_REF = 90.0


def insulin_sensitivity(p: dict, W: jnp.ndarray, eff_met: jnp.ndarray, eff_ino: jnp.ndarray,
                        eff_glp: jnp.ndarray) -> jnp.ndarray:
    weight_term = (p["W0"] / W) ** p["alpha_W_SI"]
    drug_term = (1.0 + p["Emax_met_SI"] * eff_met) * (1.0 + p["Emax_ino_SI"] * eff_ino) * (
        1.0 + p["Emax_glp_SI"] * eff_glp)
    return p["S_I"] * weight_term * drug_term


def fasting_steady_state(p: dict, S_I: jnp.ndarray, eff_met: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    R0 = p["R0"] * (1.0 - p["Emax_met_HGP"] * eff_met)
    beta = p["beta"]
    pb = p["p_beta"]

    def F(G):
        I = beta * (G / G_REF) ** pb
        return (p["E_G0"] + S_I * I) * G - R0

    def dF(G):
        I = beta * (G / G_REF) ** pb
        dI = beta * pb * (G / G_REF) ** (pb - 1.0) / G_REF
        return p["E_G0"] + S_I * I + S_I * dI * G

    G = jnp.asarray(G_REF) * jnp.ones_like(S_I)
    for _ in range(12):
        G = jnp.clip(G - F(G) / dF(G), 40.0, 400.0)
    I = beta * (G / G_REF) ** pb
    return G, I


def weight_target(p: dict, eff_glp: jnp.ndarray) -> jnp.ndarray:
    loss = p["lifestyle_wl_frac"] + p["Emax_glp_W"] * eff_glp
    return p["W0"] * (1.0 - jnp.clip(loss, 0.0, 0.5))


def dW_dt(p: dict, W: jnp.ndarray, eff_glp: jnp.ndarray) -> jnp.ndarray:
    return -(W - weight_target(p, eff_glp)) / p["tau_W"]
