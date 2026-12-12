# PCOS tipping-point digital twin

Research software for a mechanistic digital twin of polycystic ovary syndrome (PCOS). The model couples the
hypothalamic-pituitary axis, a follicle-resolved ovary, hepatic SHBG and free testosterone, fasting
glucose-insulin metabolism and six intervention levers. For each twin it

- estimates whether anovulation is a stable state of her dynamics and how strongly it holds (lock-in score);
- searches for the lowest-burden regimen that restores ovulation during treatment, and separately for the
  lowest-burden regimen after which cycling persists once treatment stops;
- identifies patient-level mechanism parameters from one set of routine labs by Bayesian inference;
- generates a virtual population calibrated to NHANES 2021-2023 and compares emergent behaviour with published
  trials and cohorts.

> Research prototype. Outputs are model simulations and must not be used for diagnosis, treatment, or dosing
> decisions.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python scripts/fetch_nhanes.py        # download NHANES 2021-2023 and build the reference summary
python scripts/build_vpop.py -n 1200  # virtual population and identification surrogate
python scripts/run_validation.py      # out-of-sample benchmarks -> data/derived/validation_report.json
python scripts/run_sensitivity.py     # Sobol indices -> data/derived/sensitivity.json

uvicorn pcos_twin.api.main:app --reload          # API on http://127.0.0.1:8000 (docs at /docs)
cd web && npm install && npm run dev             # dashboard on http://localhost:5173
```

Docker: `docker compose up --build` serves the API and the built dashboard on port 8000. Add
`--profile llm` to start an Ollama container for interpretation reports.

## Interpretation reports

Reports are always produced from a deterministic template. A language model can add a narrative:

| Variable | Default | Meaning |
|---|---|---|
| `PCOS_TWIN_LLM_PROVIDER` | `ollama` | `ollama`, `openai`, `anthropic` or `none` |
| `PCOS_TWIN_LLM_MODEL` | `llama3.2:3b` | Model name for the provider |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama endpoint |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL` | unset | OpenAI-compatible endpoint |
| `ANTHROPIC_API_KEY` | unset | Anthropic endpoint |

The model receives only facts extracted from the result. Every number in its narrative is checked against those
facts; unmatched numbers are reported as unverified. Keys are read from the environment and never stored.

## Repository layout

```
engine/pcos_twin/
  params/       parameter registry (defaults.yaml with units, basis, source and priors; presets.yaml)
  models/       HPO axis, ovary and follicle cohort, SHBG and free T, metabolism, PK/PD, coupled system
  simulate/     Diffrax solver
  data/         NHANES 2021-2023 ingestion and survey-weighted summaries
  calibrate/    reference-twin calibration targets; virtual population and NHANES weighting
  identify/     identification surrogate and NumPyro twin posterior
  stability/    ovulation detection, lock-in score, minimal-intervention search
  sensitivity/  Sobol indices
  validate/     published benchmarks
  reports/      template and LLM interpretation with grounding check
  api/          FastAPI application, job runner, services
web/            React + TypeScript + Vite + Plotly dashboard
scripts/        data, calibration, population, validation and sensitivity pipelines
docs/           ARCHITECTURE.md, MODEL.md
tests/          pytest suite
```

## Data

NHANES files are public-domain data from the US National Center for Health Statistics. Raw `.xpt` files are
downloaded by `scripts/fetch_nhanes.py` and are not committed. Derived JSON summaries in `data/derived/` are
committed so that the API and dashboard work without the raw data.

## Checks

```bash
ruff check engine tests scripts
pyright
pytest
cd web && npm run build
```

## Licence

MIT. See `LICENSE`.
