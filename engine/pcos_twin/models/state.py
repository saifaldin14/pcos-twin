"""State-vector layout shared by all model modules.

Time is in days. The follicle cohort occupies the tail of the state vector so that
the cohort size is a single constant (N_FOLLICLES) and pool size is a continuous
patient parameter applied through a soft mask.
"""

from __future__ import annotations

import jax.numpy as jnp

SCALAR_STATES: tuple[str, ...] = (
    "RP_LH",  # pituitary LH reserve pool (IU/L-equivalent)
    "LH",  # serum LH (IU/L)
    "RP_FSH",  # pituitary FSH reserve pool
    "FSH",  # serum FSH (IU/L)
    "E2",  # serum oestradiol (pg/mL)
    "P4",  # serum progesterone (ng/mL)
    "Inh",  # serum inhibin (pg/mL, A+B lumped)
    "T",  # serum total testosterone (ng/mL)
    "SHBG",  # serum SHBG (nmol/L)
    "AMH",  # serum AMH (ng/mL)
    "f",  # GnRH/LH pulse frequency (pulses/h)
    "Zs",  # surge-generator activity (0-1), excitable switch driven by oestradiol
    "Rs",  # surge-generator refractoriness (0-1)
    "L1",  # luteal compartment 1 (corpus luteum age chain)
    "L2",
    "L3",
    "W",  # body weight (kg)
    "OV",  # cumulative ovulations
    "D_met",  # metformin effect compartment (fraction of reference dose)
    "D_let",  # letrozole concentration (mg-equivalent)
    "D_glp",  # GLP-1RA exposure (fraction of maintenance dose)
    "D_ino",  # myo-inositol effect compartment
    "D_coc",  # combined oral contraceptive effect compartment
    "D_gan",  # GnRH-antagonist effect compartment
)

N_FOLLICLES: int = 60
N_SCALAR: int = len(SCALAR_STATES)
N_STATE: int = N_SCALAR + N_FOLLICLES
IDX: dict[str, int] = {name: i for i, name in enumerate(SCALAR_STATES)}
FOLLICLE_SLICE = slice(N_SCALAR, N_STATE)

# Fixed rank of each follicle slot in [0, 1]; lower rank means lower FSH threshold.
FOLLICLE_RANK = jnp.linspace(0.0, 1.0, N_FOLLICLES)


def unpack(y: jnp.ndarray) -> dict[str, jnp.ndarray]:
    out = {name: y[..., i] for name, i in IDX.items()}
    out["s"] = y[..., FOLLICLE_SLICE]
    return out


def pack(values: dict[str, jnp.ndarray], s: jnp.ndarray) -> jnp.ndarray:
    scal = jnp.stack([jnp.asarray(values[name], dtype=s.dtype) for name in SCALAR_STATES])
    return jnp.concatenate([scal, s])
