"""Request and response schemas for the REST API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ScenarioIn(BaseModel):
    preset: str | None = Field(default="healthy", description="Named parameter preset")
    overrides: dict[str, float] = Field(default_factory=dict, description="Parameter overrides")


class RegimenIn(BaseModel):
    lifestyle: float | None = Field(default=None, ge=0, le=0.3, description="Target weight-loss fraction")
    metformin: float | None = Field(default=None, ge=0, le=2550, description="mg/day")
    inositol: float | None = Field(default=None, ge=0, le=4, description="g/day")
    letrozole: float | None = Field(default=None, ge=0, le=7.5, description="mg/day for 5-day courses")
    glp1: float | None = Field(default=None, ge=0, le=1.5, description="fraction of maintenance dose")
    cocp: float | None = Field(default=None, ge=0, le=1, description="1 = on (21/7)")
    gnrh_antagonist: float | None = Field(default=None, ge=0, le=1.5, description="fraction of reference")

    def as_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.model_dump().items() if v not in (None, 0, 0.0)}


class SimulateIn(ScenarioIn):
    days: float = Field(default=168.0, gt=0, le=730)
    burn_in: float = Field(default=150.0, ge=0, le=720)
    regimen: RegimenIn | None = None
    treatment_days: float = Field(default=84.0, gt=0, le=365)
    points_per_day: int = Field(default=2, ge=1, le=8)


class LockInIn(ScenarioIn):
    n_phases: int = Field(default=6, ge=2, le=12)
    n_lambda: int = Field(default=6, ge=3, le=11)


class InterveneIn(ScenarioIn):
    levers: list[str] | None = None
    max_combo: int = Field(default=2, ge=1, le=2)
    treatment_days: float = Field(default=84.0, gt=14, le=365)
    follow_up_days: float = Field(default=84.0, gt=14, le=365)


class TwinIn(BaseModel):
    labs: dict[str, float] = Field(description="Lab values: T (ng/mL), SHBG (nmol/L), AMH (ng/mL), "
                                   "LH and FSH (IU/L), E2 (pg/mL), insulin (uU/mL), glucose (mg/dL), "
                                   "AFC_per_ovary")
    weight_kg: float = Field(gt=30, lt=250)
    height_m: float = Field(gt=1.2, lt=2.2)
    regular_cycles: bool | None = None
    num_samples: int = Field(default=600, ge=100, le=4000)
    n_predictive: int = Field(default=12, ge=0, le=64)
    lock_in: bool = True


class ReportIn(BaseModel):
    kind: Literal["simulation", "lockin", "intervention", "twin", "population", "validation"]
    payload: dict
    provider: str | None = None
    model: str | None = None


class JobOut(BaseModel):
    id: str
    status: str
