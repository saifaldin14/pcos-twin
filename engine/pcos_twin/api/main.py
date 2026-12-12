"""FastAPI application for the PCOS tipping-point twin."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .. import DISCLAIMER, __version__
from ..reports.report import build_report
from . import services
from .jobs import JobRunner, JobStore
from .schemas import InterveneIn, JobOut, LockInIn, ReportIn, SimulateIn, TwinIn

_runner: JobRunner | None = None


def runner() -> JobRunner:
    assert _runner is not None
    return _runner


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _runner
    db = Path(os.environ.get("PCOS_TWIN_JOBS", services.ROOT / "data" / "jobs.sqlite"))
    _runner = JobRunner(JobStore(db))
    yield
    _runner.shutdown()


app = FastAPI(title="PCOS tipping-point digital twin", version=__version__, lifespan=lifespan,
              description=DISCLAIMER)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("PCOS_TWIN_CORS", "http://localhost:5173,http://127.0.0.1:5173").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


def _check_scenario(preset: str | None, overrides: dict[str, float]) -> None:
    try:
        services.build_params(preset, overrides)
    except KeyError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "version": __version__, "disclaimer": DISCLAIMER}


@app.get("/api/params")
def params() -> dict:
    reg = services.registry()
    return {"parameters": [p.to_dict() for p in reg.parameters.values()]}


@app.get("/api/presets")
def presets() -> dict:
    reg = services.registry()
    return {"presets": [{"name": k, "label": v.get("label", k), "description": v.get("description", ""),
                         "overrides": v.get("overrides", {})} for k, v in reg.presets.items()]}


@app.get("/api/levers")
def levers() -> dict:
    from ..stability.intervene import LEVERS

    return {"levers": [vars(v) for v in LEVERS.values()]}


@app.post("/api/simulate")
def simulate(req: SimulateIn) -> dict:
    _check_scenario(req.preset, req.overrides)
    try:
        return services.simulate_scenario(req.preset, req.overrides, req.days, req.burn_in,
                                          req.regimen.as_dict() if req.regimen else None,
                                          req.treatment_days, req.points_per_day)
    except RuntimeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/lockin", response_model=JobOut)
def lockin(req: LockInIn) -> JobOut:
    _check_scenario(req.preset, req.overrides)
    jid = runner().submit("lockin", req.model_dump(),
                          lambda: services.lock_in(req.preset, req.overrides, req.n_phases, req.n_lambda))
    return JobOut(id=jid, status="queued")


@app.post("/api/intervene", response_model=JobOut)
def intervene(req: InterveneIn) -> JobOut:
    _check_scenario(req.preset, req.overrides)
    jid = runner().submit("intervention", req.model_dump(),
                          lambda: services.intervene(req.preset, req.overrides, req.levers, req.max_combo,
                                                     req.treatment_days, req.follow_up_days))
    return JobOut(id=jid, status="queued")


@app.post("/api/twin", response_model=JobOut)
def twin(req: TwinIn) -> JobOut:
    jid = runner().submit("twin", req.model_dump(),
                          lambda: services.twin(req.labs, req.weight_kg, req.height_m, req.regular_cycles,
                                                req.num_samples, req.n_predictive, req.lock_in))
    return JobOut(id=jid, status="queued")


@app.get("/api/jobs")
def jobs() -> dict:
    return {"jobs": runner().store.recent()}


@app.get("/api/jobs/{jid}")
def job(jid: str) -> dict:
    j = runner().store.get(jid)
    if j is None:
        raise HTTPException(status_code=404, detail="job not found")
    return j


@app.get("/api/population")
def population() -> dict:
    data = services.load_json("vpop_summary.json")
    if data is None:
        raise HTTPException(status_code=404, detail="virtual population not built; run scripts/build_vpop.py")
    return data


@app.get("/api/nhanes")
def nhanes() -> dict:
    data = services.load_json("nhanes_reference.json")
    if data is None:
        raise HTTPException(status_code=404, detail="NHANES reference not built; run scripts/fetch_nhanes.py")
    return data


@app.get("/api/validation")
def validation() -> dict:
    data = services.load_json("validation_report.json")
    if data is None:
        raise HTTPException(status_code=404, detail="validation not run; run scripts/run_validation.py")
    return data


@app.post("/api/report")
def report(req: ReportIn) -> dict:
    return build_report(req.kind, req.payload, req.provider, req.model)


_web = services.ROOT / "web" / "dist"
if _web.exists():
    app.mount("/", StaticFiles(directory=_web, html=True), name="web")
