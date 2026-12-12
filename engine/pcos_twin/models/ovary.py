"""Ovarian module: follicle cohort, corpus luteum, and ovarian hormone secretion.

Each follicle slot i has a diameter s_i (mm) and a fixed FSH threshold rank. Growth
needs FSH above a threshold that AMH raises and follicle size lowers (selection);
follicles above about 10 mm also respond to LH. Intra-ovarian androgen raises the
FSH threshold of follicles past the small antral stage, so they stall and regress unless
FSH rises. Follicles without support regress
to the recruitable size, which represents replacement by a newly recruited follicle.
Ovulation is a smooth flux gated by the LH surge and follicle size; ovulated mass
enters a three-compartment corpus luteum chain that sets the luteal lifespan. The surge
also luteinises remaining large follicles, and luteal progesterone withdraws growth
support so no follicle is selected during the luteal phase.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .state import FOLLICLE_RANK, N_FOLLICLES
from .switches import hill, hill_down, sigmoid


def pool_mask(p: dict) -> jnp.ndarray:
    idx = jnp.arange(N_FOLLICLES)
    return jax.nn.sigmoid(2.0 * (p["n_pool"] - idx - 0.5))


def fsh_threshold(p: dict, s: jnp.ndarray, AMH: jnp.ndarray, androgen_local: jnp.ndarray) -> jnp.ndarray:
    base = p["theta_FSH"] * (1.0 + p["theta_spread"] * jnp.sqrt(FOLLICLE_RANK))
    amh = 1.0 + p["a_AMH_theta"] * AMH / (p["K_AMH_theta"] + AMH)
    selection = 1.0 - p["phi_select"] * hill(s, p["s_select"], 3.0)
    # Androgen arrest: intra-ovarian androgen lowers FSH responsiveness of follicles past the
    # small antral stage, so they stall and regress unless FSH rises (ovulation induction).
    arr = hill(androgen_local, p["K_arrest"], p["n_arrest"])
    arrest = 1.0 + p["a_arrest"] * arr * sigmoid(s, p["s_arrest"], 1.0)
    return base * amh * selection * arrest


def theca_androgen(p: dict, LH: jnp.ndarray, s: jnp.ndarray, mask: jnp.ndarray,
                   insulin: jnp.ndarray, eff_let: jnp.ndarray) -> jnp.ndarray:
    """Ovarian testosterone secretion (ng/mL-equivalent production)."""
    theca_mass = jnp.sum(mask * jnp.sqrt(jnp.maximum(s, 0.1) / 5.0)) / 24.0
    lh_drive = hill(LH, p["K_LH_T"], 1.5)
    ins_drive = 1.0 + p["gamma_ins_theca"] * insulin / p["I_ref"]
    let_boost = 1.0 + p["let_T_boost"] * eff_let
    return p["t_theca"] * p["theca_activity"] * theca_mass * lh_drive * ins_drive * let_boost


def follicle_growth(p: dict, s: jnp.ndarray, FSH: jnp.ndarray, LH: jnp.ndarray, AMH: jnp.ndarray,
                    P4: jnp.ndarray, androgen_local: jnp.ndarray,
                    ov_gate: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    theta = fsh_threshold(p, s, AMH, androgen_local)
    h_fsh = hill(FSH, theta, p["n_FSH"])
    # LH sustains only follicles that FSH has already selected (LH receptor acquisition).
    h_lh = sigmoid(s, p["s_LHR"], 1.0) * hill(LH, p["K_LH_fol"], 2.0) * h_fsh ** 0.5
    support = (1.0 - (1.0 - h_fsh) * (1.0 - h_lh)) * hill_down(s, p["s_postmature"], 12.0)
    support = support * hill_down(P4, p["K_P4_fol"], 2.0)
    size_rate = p["g_small"] + (1.0 - p["g_small"]) * hill(s, p["s_select"], 2.0)
    grow = p["r_grow"] * size_rate * support * (1.0 - s / p["s_max"])
    regress = p["r_atresia"] * (1.0 - support) * (s - p["s_min"])
    ov_rate = p["k_ov"] * ov_gate * sigmoid(s, p["s_ov"], 1.0)
    luteinise = p["k_lut"] * ov_gate * sigmoid(s, p["s_LHR"], 1.0) * (s - p["s_min"])
    ds = grow - regress - ov_rate * (s - p["s_min"]) - luteinise
    ov_flux = ov_rate * (s - p["s_min"]) / (p["s_ov"] - p["s_min"])
    return ds, ov_flux


def ovulation_gate(p: dict, LH: jnp.ndarray) -> jnp.ndarray:
    return hill(LH, p["K_LH_ov"], 12.0)


def luteal_chain(p: dict, L1: jnp.ndarray, L2: jnp.ndarray, L3: jnp.ndarray,
                 ov_flux_total: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    k = 3.0 / p["luteal_span"]
    return ov_flux_total - k * L1, k * (L1 - L2), k * (L2 - L3)


def oestradiol_production(p: dict, s: jnp.ndarray, mask: jnp.ndarray, FSH: jnp.ndarray, AMH: jnp.ndarray,
                          L2: jnp.ndarray, L3: jnp.ndarray, eff_let: jnp.ndarray) -> jnp.ndarray:
    granulosa = jnp.sum(mask * (s / 10.0) ** 6)
    aromatase = hill(FSH, p["K_FSH_arom"], 1.0) * hill_down(AMH, p["K_AMH_arom"], 1.0)
    aromatase = aromatase * (1.0 - p["Emax_let_arom"] * eff_let)
    luteal = p["e_CL"] * (L2 + L3) * (1.0 - p["Emax_let_arom"] * eff_let)
    return p["e0"] + p["e_fol"] * granulosa * aromatase + luteal


def progesterone_production(p: dict, L2: jnp.ndarray, L3: jnp.ndarray) -> jnp.ndarray:
    return p["p0"] + p["p_CL"] * (L2 + L3)


def inhibin_production(p: dict, s: jnp.ndarray, mask: jnp.ndarray, L2: jnp.ndarray,
                       L3: jnp.ndarray) -> jnp.ndarray:
    inh_b = jnp.sum(mask * sigmoid(s, 6.0, 1.5) * hill_down(s, 14.0, 6.0))
    inh_a = jnp.sum(mask * hill(s, 14.0, 6.0) * (s / 10.0) ** 2)
    return p["i0"] + p["i_B"] * inh_b + p["i_A"] * inh_a + p["i_CL"] * (L2 + L3)


def amh_production(p: dict, s: jnp.ndarray, mask: jnp.ndarray, androgen_local: jnp.ndarray) -> jnp.ndarray:
    small_antral = mask * hill_down(s, 9.0, 8.0)
    per_follicle = p["amh_per_follicle"] * (1.0 + p["amh_androgen"] * hill(androgen_local, 1.0, 2.0))
    return p["amh_base"] + per_follicle * jnp.sum(small_antral)


def antral_follicle_count(s: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
    """Follicles 2-9 mm per ovary (cohort spans both ovaries)."""
    return 0.5 * jnp.sum(mask * sigmoid(s, 1.9, 0.05) * hill_down(s, 9.5, 20.0))
