"""Hypothalamic-pituitary module.

GnRH pulse frequency f relaxes toward a target set by sex-steroid negative feedback.
The PCOS neuroendocrine defect enters as a reduced feedback gain (fb_gain < 1) and as
androgen-mediated impairment of progesterone feedback, rather than as a fixed frequency
offset. Pituitary LH and FSH each have a reserve pool (synthesis) and a serum pool
(release and clearance). High pulse frequency favours LH synthesis and low frequency
favours FSH synthesis. Sustained high oestradiol with low progesterone triggers an
excitable surge generator that multiplies gonadotropin release.
"""

from __future__ import annotations

import jax.numpy as jnp

from .switches import hill, hill_down


def feedback_strength(p: dict, P4: jnp.ndarray, E2: jnp.ndarray, free_T_pg: jnp.ndarray,
                      eff_coc: jnp.ndarray) -> jnp.ndarray:
    androgen_block = hill_down(free_T_pg, p["K_FT_fb"], p["n_FT_fb"])
    steroid = P4 / p["K_P4_f"] + E2 / p["K_E2_f"] + p["coc_fb"] * eff_coc
    return p["fb_gain"] * androgen_block * steroid


def gnrh_target_frequency(p: dict, fb: jnp.ndarray) -> jnp.ndarray:
    return p["f_min"] + (p["f_max"] - p["f_min"]) / (1.0 + fb)


def surge_gate(p: dict, E2: jnp.ndarray, P4: jnp.ndarray) -> jnp.ndarray:
    return hill(E2, p["E2_surge"], p["n_surge"]) * hill_down(P4, p["K_P4_surge"], 2.0)


def surge_generator(p: dict, Z: jnp.ndarray, R: jnp.ndarray,
                    gate: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Excitable all-or-none surge switch.

    Oestradiol above threshold (with low progesterone) triggers the switch; once past
    its unstable point the activity is self-sustaining (as the GnRH surge is), so the
    fall of oestradiol after the surge does not abort it. Refractoriness R terminates
    the surge within about two days and recovers over the following cycle.
    """
    excite = (p["z_basal"] * gate + hill(Z, p["K_Z"], 2.0)) * hill_down(R, p["K_R"], 4.0) * (1.0 - Z)
    dZ = p["k_Z"] * (excite - p["k_Z_off"] * Z)
    dR = p["k_R_on"] * hill(Z, 0.3, 4.0) * (1.0 - R) - p["k_R_off"] * R
    return dZ, dR


def lh_dynamics(p: dict, RP: jnp.ndarray, LH: jnp.ndarray, f: jnp.ndarray, E2: jnp.ndarray,
                P4: jnp.ndarray, surge: jnp.ndarray, eff_gan: jnp.ndarray,
                eff_coc: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    freq_pref = hill(f, p["K_f_LH"], 2.0)
    syn = (p["v0_LH"] + p["v1_LH"] * hill(E2, p["Km_E2_LH"], p["n_E2_LH"])) * freq_pref
    syn = syn / (1.0 + P4 / p["Ki_P4_LH"]) / (1.0 + p["coc_syn"] * eff_coc)
    rel = (p["k0_rel_LH"] + p["k1_rel_LH"] * f) * (1.0 + p["c_surge_LH"] * surge**2)
    rel = rel * (1.0 - p["Emax_gan"] * eff_gan)
    dRP = syn - rel * RP
    dLH = rel * RP - p["k_clear_LH"] * LH
    return dRP, dLH


def fsh_dynamics(p: dict, RP: jnp.ndarray, FSH: jnp.ndarray, f: jnp.ndarray, E2: jnp.ndarray,
                 P4: jnp.ndarray, Inh: jnp.ndarray, surge: jnp.ndarray, eff_gan: jnp.ndarray,
                 eff_coc: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    freq_pref = hill_down(f, p["K_f_FSH"], 2.0)
    syn = p["v_FSH"] * freq_pref / (1.0 + Inh / p["Ki_Inh_FSH"] + E2 / p["Ki_E2_FSH"]
                                    + P4 / p["Ki_P4_FSH"])
    syn = syn / (1.0 + p["coc_syn"] * eff_coc)
    rel = (p["k0_rel_FSH"] + p["k1_rel_FSH"] * f) * (1.0 + p["c_surge_FSH"] * surge**2)
    rel = rel * (1.0 - p["Emax_gan"] * eff_gan)
    dRP = syn - rel * RP
    dFSH = rel * RP - p["k_clear_FSH"] * FSH
    return dRP, dFSH
