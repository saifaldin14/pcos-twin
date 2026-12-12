"""Bayesian identification of a patient's digital twin from routine labs.

Latent variables are log-multipliers of the patient-level parameters with the
registry's lognormal priors. A trained surrogate predicts the cycle-averaged log mean
and within-cycle log SD of each observable. A single lab value drawn on an unknown cycle
day is modelled as log y ~ Normal(mean, sqrt(sigma_assay^2 + sd_cycle^2)). Reported
cycle status enters as a Bernoulli observation of sustained ovulation. Posterior draws
are then re-simulated with the full mechanistic model (posterior predictive check).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

from ..calibrate.vpop import SUMMARY_VARS
from ..params.registry import ParameterRegistry
from .surrogate import Surrogate

# Analytical plus biological measurement error on the log scale (assay CVs); AMH and
# testosterone use wider values to reflect assay disagreement in the literature.
ASSAY_LOG_SD = {
    "T": 0.15, "SHBG": 0.10, "free_T": 0.18, "AMH": 0.20, "LH": 0.15, "FSH": 0.12, "E2": 0.20,
    "insulin": 0.20, "glucose": 0.06, "AFC_per_ovary": 0.20,
}

LAB_ALIASES = {"testosterone": "T", "amh": "AMH", "lh": "LH", "fsh": "FSH", "shbg": "SHBG",
               "estradiol": "E2", "afc": "AFC_per_ovary"}


@dataclass
class TwinPosterior:
    samples: dict[str, list[float]]
    summary: dict[str, dict[str, float]]
    ovulatory_probability: float
    observed: dict[str, float]
    diagnostics: dict

    def to_dict(self) -> dict:
        return asdict(self)

    def draw_parameters(self, base: dict, n: int, seed: int = 0) -> list[dict]:
        rng = np.random.default_rng(seed)
        total = len(next(iter(self.samples.values())))
        idx = rng.choice(total, size=min(n, total), replace=False)
        out = []
        for i in idx:
            p = dict(base)
            for k, v in self.samples.items():
                p[k] = float(v[i])
            out.append(p)
        return out


def normalise_labs(labs: dict[str, float]) -> dict[str, float]:
    out = {}
    for k, v in labs.items():
        if v is None:
            continue
        key = LAB_ALIASES.get(k, k)
        if key in SUMMARY_VARS:
            out[key] = float(v)
    return out


def identify_twin(surrogate: Surrogate, labs: dict[str, float], weight_kg: float, height_m: float,
                  regular_cycles: bool | None, num_warmup: int = 500, num_samples: int = 1000,
                  seed: int = 0) -> TwinPosterior:
    reg = ParameterRegistry.load()
    names = reg.patient_parameters()
    ref = np.array([reg.parameters[n].value for n in names])
    sds = np.array([reg.parameters[n].prior_sd for n in names])
    obs = normalise_labs(labs)
    obs_names = list(obs)
    obs_idx = [surrogate.outputs.index(f"mlog_{v}") for v in obs_names]
    sd_idx = [surrogate.outputs.index(f"slog_{v}") for v in obs_names]
    y_obs = jnp.log(jnp.asarray([obs[v] for v in obs_names]))
    assay = jnp.asarray([ASSAY_LOG_SD[v] for v in obs_names])
    in_pos = {n: surrogate.inputs.index(n) for n in names}
    w_pos = surrogate.inputs.index("W0")
    h_pos = surrogate.inputs.index("height_m")

    def model():
        z = numpyro.sample("z", dist.Normal(jnp.zeros(len(names)), 1.0))
        logp = jnp.log(ref) + sds * z
        x = jnp.zeros(len(surrogate.inputs))
        for i, n in enumerate(names):
            x = x.at[in_pos[n]].set(logp[i])
        x = x.at[w_pos].set(jnp.log(weight_kg)).at[h_pos].set(height_m)
        out = surrogate.predict_raw(x)
        mu = out[jnp.asarray(obs_idx)] if obs_idx else jnp.zeros(0)
        # slog_* outputs are within-cycle SDs of the log value (not log SDs).
        sd_c = out[jnp.asarray(sd_idx)] if sd_idx else jnp.zeros(0)
        sd_c = jnp.clip(sd_c, 1e-3, 3.0)
        if obs_idx:
            numpyro.sample("labs", dist.Normal(mu, jnp.sqrt(assay ** 2 + sd_c ** 2)), obs=y_obs)
        logit = out[-1]
        numpyro.deterministic("p_ovulatory", jax.nn.sigmoid(logit))
        if regular_cycles is not None:
            numpyro.sample("cycles", dist.Bernoulli(logits=logit), obs=jnp.asarray(float(regular_cycles)))

    mcmc = MCMC(NUTS(model, target_accept_prob=0.85), num_warmup=num_warmup, num_samples=num_samples,
                progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed))
    s = mcmc.get_samples()
    z = np.asarray(s["z"])
    vals = np.exp(np.log(ref)[None, :] + sds[None, :] * z)
    samples = {n: vals[:, i].tolist() for i, n in enumerate(names)}
    summary = {}
    for i, n in enumerate(names):
        q = np.quantile(vals[:, i], [0.05, 0.5, 0.95])
        summary[n] = {"q05": float(q[0]), "median": float(q[1]), "q95": float(q[2]),
                      "reference": float(ref[i]),
                      "prior_shrinkage": float(1.0 - np.std(z[:, i]))}
    extra = mcmc.get_extra_fields()
    diagnostics = {"num_samples": int(z.shape[0]),
                   "divergences": int(np.sum(np.asarray(extra.get("diverging", np.zeros(1)))))}
    samples["W0"] = [float(weight_kg)] * z.shape[0]
    samples["height_m"] = [float(height_m)] * z.shape[0]
    return TwinPosterior(samples, summary, float(np.mean(np.asarray(s["p_ovulatory"]))), obs, diagnostics)
