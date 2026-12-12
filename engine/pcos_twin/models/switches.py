"""Smooth switching functions used throughout the model (all differentiable)."""

from __future__ import annotations

import jax.numpy as jnp


def hill(x: jnp.ndarray, k: jnp.ndarray | float, n: jnp.ndarray | float) -> jnp.ndarray:
    """Increasing Hill function x^n / (k^n + x^n) evaluated stably for x >= 0."""
    x = jnp.maximum(x, 0.0)
    r = (x / k) ** n
    return r / (1.0 + r)


def hill_down(x: jnp.ndarray, k: jnp.ndarray | float, n: jnp.ndarray | float) -> jnp.ndarray:
    return 1.0 - hill(x, k, n)


def sigmoid(x: jnp.ndarray, centre: jnp.ndarray | float, width: jnp.ndarray | float) -> jnp.ndarray:
    return 0.5 * (1.0 + jnp.tanh((x - centre) / width))


def window(t: jnp.ndarray, start: jnp.ndarray | float, stop: jnp.ndarray | float,
           width: float = 0.05) -> jnp.ndarray:
    """Smooth indicator of start <= t < stop."""
    return sigmoid(t, start, width) * (1.0 - sigmoid(t, stop, width))


def periodic_window(t: jnp.ndarray, period: jnp.ndarray | float, start: jnp.ndarray | float,
                    stop: jnp.ndarray | float, width: float = 0.05) -> jnp.ndarray:
    """Smooth indicator of start <= (t mod period) < stop without a discontinuity at wrap."""
    phase = jnp.mod(t, period)
    return window(phase, start, stop, width)
