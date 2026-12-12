"""Parameter registry with provenance.

Parameters live in ``defaults.yaml``. ``ParameterRegistry`` exposes their metadata and
builds the plain ``dict[str, float]`` pytree consumed by the JAX model. Named presets
(for example the PCOS reference phenotypes) are stored as overrides in ``presets.yaml``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from typing import Any

import jax.numpy as jnp
import yaml

BASIS_VALUES = ("literature", "fallback", "calibrated", "assumption")


@dataclass(frozen=True)
class Parameter:
    name: str
    value: float
    unit: str
    module: str
    description: str
    basis: str
    source: str | None = None
    patient: bool = False
    prior_sd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "module": self.module,
            "description": self.description,
            "basis": self.basis,
            "source": self.source,
            "patient": self.patient,
            "prior_sd": self.prior_sd,
        }


@dataclass
class ParameterRegistry:
    parameters: dict[str, Parameter]
    presets: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def load(cls) -> ParameterRegistry:
        return _load_registry()

    def defaults(self) -> dict[str, float]:
        return {k: float(v.value) for k, v in self.parameters.items()}

    def patient_parameters(self) -> list[str]:
        return [k for k, v in self.parameters.items() if v.patient and v.prior_sd > 0]

    def build(self, preset: str | None = None, overrides: dict[str, float] | None = None) -> dict[str, float]:
        values = self.defaults()
        if preset is not None:
            if preset not in self.presets:
                raise KeyError(f"unknown preset {preset!r}; available: {sorted(self.presets)}")
            values.update(self.presets[preset]["overrides"])
        if overrides:
            unknown = set(overrides) - set(values)
            if unknown:
                raise KeyError(f"unknown parameter(s): {sorted(unknown)}")
            values.update({k: float(v) for k, v in overrides.items()})
        return values

    @staticmethod
    def to_jax(values: dict[str, float]) -> dict[str, jnp.ndarray]:
        return {k: jnp.asarray(v, dtype=jnp.float64) for k, v in values.items()}


@lru_cache(maxsize=1)
def _load_registry() -> ParameterRegistry:
    pkg = resources.files("pcos_twin.params")
    raw = yaml.safe_load(pkg.joinpath("defaults.yaml").read_text())
    params: dict[str, Parameter] = {}
    for name, entry in raw.items():
        basis = entry.get("basis", "assumption")
        if basis not in BASIS_VALUES:
            raise ValueError(f"parameter {name}: invalid basis {basis!r}")
        params[name] = Parameter(
            name=name,
            value=float(entry["value"]),
            unit=str(entry.get("unit", "-")),
            module=str(entry.get("module", "")),
            description=str(entry.get("description", "")),
            basis=basis,
            source=entry.get("source"),
            patient=bool(entry.get("patient", False)),
            prior_sd=float(entry.get("prior_sd", 0.0)),
        )
    presets_raw = yaml.safe_load(pkg.joinpath("presets.yaml").read_text()) or {}
    for pname, preset in presets_raw.items():
        unknown = set(preset.get("overrides", {})) - set(params)
        if unknown:
            raise ValueError(f"preset {pname}: unknown parameters {sorted(unknown)}")
    return ParameterRegistry(parameters=params, presets=presets_raw)
