# Architecture

## Purpose

The software implements the tipping-point formulation of polycystic ovary syndrome (PCOS) proposed in the
accompanying literature review. Anovulation is treated as a patient-specific stable state of a coupled
hypothalamic-pituitary-ovarian, follicular, hepatic and metabolic model. For each twin the engine estimates how
strongly that state holds (lock-in score) and searches for the lowest-burden regimen that moves the twin into the
ovulatory basin, distinguishing regimens that only drive ovulation while given from regimens after which cycling
persists. The software is for research use and uses public data only.

## Components

```
                 NHANES 2021-2023 (.xpt)                         literature parameters
                          │                                              │
                 data/nhanes.py ─────────────► reference summary   params/defaults.yaml + presets.yaml
                          │                    (weighted quantiles,       │  (value, unit, basis, source, prior)
                          ▼                     log-joint moments)        ▼
               calibrate/vpop.py ◄──────────────────────────────── params/registry.py
          (prior sampling, simulation,                                    │
           raking to NHANES bins,                                       ▼
           Rotterdam scoring)                  models/ (hpo, ovary, shbg, metabolic, pkpd, coupled)
                          │                                               │
                          ▼                                               ▼
        identify/surrogate.py ◄── library      simulate/solver.py (Diffrax Tsit5, adaptive PID, x64)
        identify/twin.py (NumPyro NUTS)                                   │
                          │                     stability/ cycles.py · basin.py · intervene.py
                          ▼                                               │
                       api/ (FastAPI, job runner, SQLite job store) ◄─────┘
                          │             reports/ (template + LLM providers + grounding check)
                          ▼
                       web/ (React, TypeScript, Vite, Plotly)
```

## Technology choices

| Layer | Choice | Reason |
|---|---|---|
| Numerical core | JAX with 64-bit floats | Differentiable model, `jit` compilation, `vmap` over virtual women and initial states |
| ODE integration | Diffrax (Tsit5, PID step control) | Adaptive, differentiable solves inside JAX; one compiled solver reused across patients |
| Bayesian twin | NumPyro NUTS on a JAX surrogate | Gradient-based sampling in seconds; posterior draws re-simulated with the full model |
| Sensitivity | SALib (Sobol, Saltelli sampling) | Standard global sensitivity indices with confidence intervals |
| Data | pandas `read_sas` for XPT, Parquet cache | No extra dependencies for NHANES transport files |
| API | FastAPI, Pydantic v2, thread job runner, SQLite store | Typed contracts, OpenAPI docs at `/docs`, long jobs survive restarts |
| Interface | React 19, TypeScript, Vite, Plotly | Interactive scientific plots with a typed client |
| Reports | Provider interface: Ollama (default), OpenAI-compatible, Anthropic | Local and private by default; keys only from the environment |
| Quality | pytest, ruff, pyright, GitHub Actions, Docker | Reproducible checks and deployment |

## Model structure

State vector (days as the time unit): 24 scalar states and a cohort of 60 follicle diameters.

- **Hypothalamus and pituitary** (`models/hpo.py`). GnRH pulse frequency relaxes toward a target set by
  progesterone feedback; the PCOS neuroendocrine defect is a reduced feedback gain plus androgen-mediated
  feedback impairment. LH and FSH each have a reserve pool and a serum pool; high frequency favours LH and low
  frequency favours FSH. The LH surge is an excitable switch (activity Z, refractoriness R) triggered by high
  oestradiol with low progesterone; once triggered it is self-sustaining for about two days.
- **Ovary** (`models/ovary.py`). Follicles grow when FSH exceeds a threshold that AMH raises and follicle size
  lowers (selection); large follicles also respond to LH. Intra-ovarian androgen arrests growth beyond the small
  antral stage. Ovulation is a smooth flux gated by the surge and follicle size and feeds a three-compartment
  corpus luteum chain. Oestradiol, progesterone, inhibin, AMH and theca testosterone are produced from the cohort
  and corpus luteum. Follicles of 2-9 mm per ovary are counted against the 20-follicle PCOM threshold.
- **Liver and androgens** (`models/shbg.py`). Insulin suppresses and oestrogens raise SHBG synthesis; free
  testosterone follows the Vermeulen mass-action solution.
- **Metabolism** (`models/metabolic.py`). Fasting glucose and insulin solve a Topp-type steady state with insulin
  sensitivity that scales with body weight and insulin-sensitising drugs; weight relaxes toward a target set by
  lifestyle change or GLP-1 receptor agonism. Metabolic and theca insulin sensitivities are separate parameters.
- **Pharmacology** (`models/pkpd.py`). Metformin, myo-inositol, letrozole (5-day courses), GLP-1 receptor agonist,
  combined oral contraceptive (21/7) and low-dose GnRH antagonist enter as smooth daily-average inputs with one
  exposure or effect state each.

## Tipping-point analysis

`stability/basin.py` computes the lock-in score. The twin is integrated to its own long-run state y_a; states
y_h are sampled at six phases of the reference ovulatory cycle; the twin is restarted from mixtures
(1 - λ) y_a + λ y_h and classified as cycling if it shows at least two ovulations in the last 90 days. The lowest
λ that leads to cycling is the basin-boundary position for that phase. The lock-in score is its mean (0 when the
twin already cycles, 1 when no tested state leads to cycling). The regime is ovulatory, bistable, or
anovulatory-monostable.

`stability/intervene.py` evaluates single levers and all pairs at discrete levels over 12 weeks of treatment and
12 weeks of follow-up, and reports the lowest-burden regimen that produces at least two ovulations on treatment
and the lowest-burden regimen after which cycling persists ("tips").

## Calibration and validation

1. **Reference twin** (`calibrate/reference.py`, `scripts/calibrate_reference.py`): CMA-ES fit of 39 structural
   parameters to 22 reference-cycle targets and PCOS archetype constraints (see `docs/MODEL.md`).
2. **Population** (`calibrate/vpop.py`, `scripts/build_vpop.py`): patient parameters from lognormal priors, body
   size from NHANES, labs on a random cycle day, and survey raking of weights to the NHANES quantile bins of
   testosterone, SHBG, AMH, LH, FSH, insulin and BMI.
3. **Twin identification** (`identify/`): an MLP surrogate trained on the population library maps parameters to
   cycle-level log means and SDs and the ovulation log-odds; NUTS samples the posterior; draws are re-simulated
   with the full model.
4. **Validation** (`validate/benchmarks.py`, `scripts/run_validation.py`): out-of-sample comparisons with
   Legro 2014, Melin 2024, Schwenck-Carvalho 2026, Gao 2025, van Keizerswaard 2022 and population prevalence.

## Reports

`reports/report.py` extracts facts deterministically from each result and always renders a template report. If
an LLM provider is reachable it receives only these facts with instructions not to add numbers, doses or advice;
every number in its output is matched against the facts, and unmatched numbers are returned as
`unverified_numbers` and shown in the interface.

## Resource limits

The engine runs on an 8 GB laptop. Long analyses run in one worker thread; populations are simulated
sequentially with one compiled solver; on small machines set
`XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"` when running several processes.
