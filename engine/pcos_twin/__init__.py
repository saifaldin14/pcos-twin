"""PCOS tipping-point digital twin (research software, not for clinical use)."""

import jax

jax.config.update("jax_enable_x64", True)

__version__ = "0.1.0"

DISCLAIMER = (
    "Research prototype. Outputs are model simulations and must not be used for "
    "diagnosis, treatment, or dosing decisions."
)
