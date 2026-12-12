"""Coupled right-hand side and derived observables of the PCOS twin."""

from __future__ import annotations

import jax.numpy as jnp

from . import hpo, metabolic, ovary, pkpd, shbg
from .state import IDX, N_STATE, SCALAR_STATES, unpack

DRUG_STATES = ("D_met", "D_let", "D_glp", "D_ino", "D_coc", "D_gan")


def _algebraic(t: jnp.ndarray, x: dict, p: dict) -> dict:
    D = {k: x[k] for k in DRUG_STATES}
    eff = pkpd.drug_effects(p, D)
    S_I = metabolic.insulin_sensitivity(p, x["W"], eff["met"], eff["ino"], eff["glp"])
    G, I = metabolic.fasting_steady_state(p, S_I, eff["met"])
    mask = ovary.pool_mask(p)
    s = x["s"]
    T_ov = ovary.theca_androgen(p, x["LH"], s, mask, I, eff["let"])
    androgen_local = T_ov / p["T_ov_ref"]
    free_T = shbg.free_testosterone(x["T"], x["SHBG"])
    return {"eff": eff, "S_I": S_I, "G": G, "I": I, "mask": mask, "T_ov": T_ov,
            "androgen_local": androgen_local, "free_T": free_T}


def rhs(t: jnp.ndarray, y: jnp.ndarray, p: dict) -> jnp.ndarray:
    x = unpack(y)
    a = _algebraic(t, x, p)
    eff = a["eff"]
    s = x["s"]

    fb = hpo.feedback_strength(p, x["P4"], x["E2"], a["free_T"], eff["coc"])
    f_target = hpo.gnrh_target_frequency(p, fb)
    gate = hpo.surge_gate(p, x["E2"], x["P4"]) * (1.0 - eff["coc"])
    dZ, dR = hpo.surge_generator(p, x["Zs"], x["Rs"], gate)
    dRP_LH, dLH = hpo.lh_dynamics(p, x["RP_LH"], x["LH"], x["f"], x["E2"], x["P4"], x["Zs"],
                                  eff["gan"], eff["coc"])
    dRP_FSH, dFSH = hpo.fsh_dynamics(p, x["RP_FSH"], x["FSH"], x["f"], x["E2"], x["P4"], x["Inh"],
                                     x["Zs"], eff["gan"], eff["coc"])

    ov_gate = ovary.ovulation_gate(p, x["LH"]) * (1.0 - eff["coc"])
    ds, ov_flux = ovary.follicle_growth(p, s, x["FSH"], x["LH"], x["AMH"], x["P4"], a["androgen_local"],
                                        ov_gate)
    ov_total = jnp.sum(a["mask"] * ov_flux)
    dL1, dL2, dL3 = ovary.luteal_chain(p, x["L1"], x["L2"], x["L3"], ov_total)

    E2_prod = ovary.oestradiol_production(p, s, a["mask"], x["FSH"], x["AMH"], x["L2"], x["L3"],
                                          eff["let"])
    P4_prod = ovary.progesterone_production(p, x["L2"], x["L3"])
    Inh_prod = ovary.inhibin_production(p, s, a["mask"], x["L2"], x["L3"])
    AMH_prod = ovary.amh_production(p, s, a["mask"], a["androgen_local"])
    T_prod = p["T_adrenal"] + a["T_ov"]

    shbg_syn = shbg.shbg_synthesis(p, a["I"], x["E2"], a["free_T"], eff["coc"])

    u = pkpd.drug_inputs(p, t)
    dD = pkpd.drug_derivatives(p, u, {k: x[k] for k in DRUG_STATES})

    d = {
        "RP_LH": dRP_LH,
        "LH": dLH,
        "RP_FSH": dRP_FSH,
        "FSH": dFSH,
        "E2": p["k_E2"] * (E2_prod - x["E2"]),
        "P4": p["k_P4"] * (P4_prod - x["P4"]),
        "Inh": p["k_Inh"] * (Inh_prod - x["Inh"]),
        "T": p["k_T"] * (T_prod - x["T"]),
        "SHBG": shbg.dSHBG_dt(p, x["SHBG"], shbg_syn),
        "AMH": (jnp.log(2.0) / p["t_half_AMH"]) * (AMH_prod - x["AMH"]),
        "f": p["k_f"] * (f_target - x["f"]),
        "Zs": dZ,
        "Rs": dR,
        "L1": dL1,
        "L2": dL2,
        "L3": dL3,
        "W": metabolic.dW_dt(p, x["W"], eff["glp"]),
        "OV": ov_total,
        **dD,
    }
    scal = jnp.stack([d[name] for name in SCALAR_STATES])
    return jnp.concatenate([scal, ds])


def observables(t: jnp.ndarray, y: jnp.ndarray, p: dict) -> dict[str, jnp.ndarray]:
    """Clinically measurable quantities derived from one state vector."""
    x = unpack(y)
    a = _algebraic(t, x, p)
    s = x["s"]
    mask = a["mask"]
    return {
        "LH": x["LH"],
        "FSH": x["FSH"],
        "LH_FSH_ratio": x["LH"] / jnp.maximum(x["FSH"], 1e-3),
        "E2": x["E2"],
        "P4": x["P4"],
        "inhibin": x["Inh"],
        "T": x["T"],
        "T_ngdl": 100.0 * x["T"],
        "SHBG": x["SHBG"],
        "free_T": a["free_T"],
        "FAI": shbg.free_androgen_index(x["T"], x["SHBG"]),
        "AMH": x["AMH"],
        "pulse_freq": x["f"],
        "surge": x["Zs"],
        "glucose": a["G"],
        "insulin": a["I"],
        "HOMA_IR": a["G"] * a["I"] / 405.0,
        "S_I": a["S_I"],
        "weight": x["W"],
        "BMI": x["W"] / p["height_m"] ** 2,
        "AFC_per_ovary": ovary.antral_follicle_count(s, mask),
        "lead_follicle_mm": jnp.max(jnp.where(mask > 0.5, s, 0.0)),
        "ovulations": x["OV"],
        "androgen_local": a["androgen_local"],
        "eff_met": a["eff"]["met"],
        "eff_let": a["eff"]["let"],
        "eff_glp": a["eff"]["glp"],
        "eff_ino": a["eff"]["ino"],
        "eff_coc": a["eff"]["coc"],
        "eff_gan": a["eff"]["gan"],
    }


def default_initial_state(p: dict) -> jnp.ndarray:
    """Early-follicular initial condition: all cohort follicles at the recruitable size."""
    y = jnp.zeros(N_STATE)
    y = y.at[IDX["RP_LH"]].set(30.0)
    y = y.at[IDX["LH"]].set(5.0)
    y = y.at[IDX["RP_FSH"]].set(30.0)
    y = y.at[IDX["FSH"]].set(6.0)
    y = y.at[IDX["E2"]].set(40.0)
    y = y.at[IDX["P4"]].set(0.5)
    y = y.at[IDX["Inh"]].set(60.0)
    y = y.at[IDX["T"]].set(0.35)
    y = y.at[IDX["SHBG"]].set(55.0)
    y = y.at[IDX["AMH"]].set(3.0)
    y = y.at[IDX["f"]].set(0.7)
    y = y.at[IDX["W"]].set(p["W0"])
    from .state import FOLLICLE_SLICE
    y = y.at[FOLLICLE_SLICE].set(p["s_min"])
    return y
