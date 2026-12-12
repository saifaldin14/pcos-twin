"""Grounded interpretation reports for simulation outputs.

Every report has two parts. ``facts`` are extracted deterministically from the result
payload, and a template renders them as plain-language text that is always available.
When an LLM provider is reachable, it receives only the facts and strict instructions,
and its narrative is checked so that every number it states appears in the facts.
Numbers that cannot be matched are listed as unverified and the narrative is flagged.
"""

from __future__ import annotations

import contextlib
import json
import re
from typing import Any

from .. import DISCLAIMER
from .llm import LLMUnavailable, get_provider

SYSTEM_PROMPT = (
    "You interpret outputs of a mechanistic research model of polycystic ovary syndrome (PCOS) "
    "for a research audience. Use only the facts provided in JSON. Do not introduce numbers, "
    "drugs, doses or outcomes that are not in the facts. Do not give medical advice, dosing "
    "recommendations or diagnoses; describe what the model simulated. State uncertainty where "
    "the facts include it. Write 2 to 4 short paragraphs of plain prose without headings or "
    "bullet points, and without rhetorical questions."
)

_NUM = re.compile(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?")


def _round(x: Any, nd: int = 2) -> Any:
    if isinstance(x, float):
        return round(x, nd)
    return x


def extract_facts(kind: str, payload: dict) -> dict:
    if kind == "simulation":
        cyc = payload.get("cycles", {})
        labs = payload.get("summary", {})
        return {
            "scenario": payload.get("scenario"),
            "regimen": payload.get("regimen") or "none",
            "ovulations_during_treatment": (cyc.get("treatment") or {}).get("n_ovulations"),
            "ovulations_after_treatment": (cyc.get("follow_up") or {}).get("n_ovulations"),
            "mean_cycle_length_days": _round((cyc.get("all") or {}).get("mean_cycle_length")),
            "mean_labs": {k: _round(v) for k, v in labs.items()},
        }
    if kind == "lockin":
        return {
            "lock_in_score": _round(payload.get("lock_in")),
            "regime": payload.get("regime"),
            "basin_fraction_ovulatory": _round(payload.get("basin_fraction")),
            "own_attractor_ovulatory": payload.get("own_attractor_ovulatory"),
        }
    if kind == "intervention":
        def brief(r):
            if not r:
                return None
            return {"regimen": r["regimen"], "burden": r["burden"],
                    "ovulations_on_treatment": r["on_treatment_ovulations"],
                    "ovulations_follow_up": r["follow_up_ovulations"]}
        res = payload.get("results", [])
        return {
            "treatment_days": payload.get("treatment_days"),
            "follow_up_days": payload.get("follow_up_days"),
            "regimens_tested": len(res),
            "regimens_with_response": sum(1 for r in res if r.get("responds")),
            "regimens_that_tip": sum(1 for r in res if r.get("tips")),
            "minimal_response": brief(payload.get("minimal_response")),
            "minimal_tipping": brief(payload.get("minimal_tipping")),
        }
    if kind == "twin":
        post = payload.get("posterior", {})
        return {
            "observed_labs": post.get("observed"),
            "probability_ovulatory": _round(post.get("ovulatory_probability")),
            "parameter_medians": {k: _round(v["median"], 3) for k, v in post.get("summary", {}).items()},
            "lock_in": _round((payload.get("lock_in") or {}).get("lock_in")),
            "regime": (payload.get("lock_in") or {}).get("regime"),
            "predictive_ovulatory_fraction": _round(payload.get("predictive", {}).get("ovulatory_fraction")),
        }
    return {k: v for k, v in payload.items() if not isinstance(v, list | dict)} | {
        k: v for k, v in payload.items() if isinstance(v, dict) and len(json.dumps(v)) < 2000}


def template_report(kind: str, facts: dict) -> str:
    f = facts
    if kind == "simulation":
        if f.get("ovulations_after_treatment") is None:
            text = (f"The simulation ran the scenario '{f.get('scenario')}' without treatment and produced "
                    f"{f.get('ovulations_during_treatment')} ovulations.")
        else:
            text = (f"The simulation ran the scenario '{f.get('scenario')}' with regimen {f.get('regimen')}. "
                    f"The model produced {f.get('ovulations_during_treatment')} ovulations during treatment and "
                    f"{f.get('ovulations_after_treatment')} after treatment stopped.")
        if f.get("mean_cycle_length_days"):
            text += f" Mean simulated cycle length was {f['mean_cycle_length_days']} days."
    elif kind == "lockin":
        text = (f"The lock-in score was {f.get('lock_in_score')} on a scale from 0 (own dynamics cycle) to 1 "
                f"(returns to anovulation even from an ovulatory state). The regime was classified as "
                f"{f.get('regime')}, and {f.get('basin_fraction_ovulatory')} of tested starting states led to "
                f"sustained cycling.")
    elif kind == "intervention":
        mr, mt = f.get("minimal_response"), f.get("minimal_tipping")
        text = (f"{f.get('regimens_tested')} regimens were simulated for {f.get('treatment_days')} days with "
                f"{f.get('follow_up_days')} days of follow-up. {f.get('regimens_with_response')} produced at "
                f"least two ovulations on treatment and {f.get('regimens_that_tip')} sustained cycling after "
                f"stopping.")
        if mr:
            text += (f" The lowest-burden responding regimen was {mr['regimen']} (burden {mr['burden']}).")
        if mt:
            text += (f" The lowest-burden regimen that tipped the model into persistent cycling was "
                     f"{mt['regimen']} (burden {mt['burden']}).")
        else:
            text += " No tested regimen tipped the model into persistent cycling."
    elif kind == "twin":
        text = (f"The twin posterior assigns a probability of {f.get('probability_ovulatory')} to sustained "
                f"ovulation. Its lock-in score was {f.get('lock_in')} ({f.get('regime')}).")
    else:
        text = "Summary facts: " + json.dumps(f, default=str)[:1500]
    return text + "\n\n" + DISCLAIMER


def _numbers(obj: Any) -> set[float]:
    found = set()
    for m in _NUM.findall(json.dumps(obj, default=str)):
        with contextlib.suppress(ValueError):
            found.add(round(float(m), 2))
    return found


def grounding_check(text: str, facts: dict) -> list[str]:
    allowed = _numbers(facts)
    allowed |= {round(a * 100, 2) for a in allowed} | {round(a / 100, 2) for a in allowed}
    allowed |= set(range(0, 11))
    bad = []
    for m in _NUM.findall(text):
        v = round(float(m), 2)
        if v not in allowed and not any(abs(v - a) <= 0.011 * max(1.0, abs(a)) for a in allowed):
            bad.append(m)
    return bad


def build_report(kind: str, payload: dict, provider: str | None = None, model: str | None = None) -> dict:
    facts = extract_facts(kind, payload)
    out: dict[str, Any] = {"kind": kind, "facts": facts, "template": template_report(kind, facts),
                           "narrative": None, "provider": None, "model": None, "grounded": None,
                           "unverified_numbers": [], "disclaimer": DISCLAIMER}
    try:
        prov = get_provider(provider, model)
        if prov is None:
            return out
        user = ("Facts (JSON):\n" + json.dumps(facts, indent=1, default=str)
                + f"\n\nWrite the interpretation of this {kind} result.")
        text = prov.complete(SYSTEM_PROMPT, user).strip()
        bad = grounding_check(text, facts)
        out.update(narrative=text, provider=prov.name, model=prov.model, grounded=not bad,
                   unverified_numbers=bad)
    except LLMUnavailable as exc:
        out["llm_error"] = str(exc)
    return out
