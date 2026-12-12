import numpy as np
import pytest

from pcos_twin.models.shbg import free_testosterone
from pcos_twin.params.registry import ParameterRegistry
from pcos_twin.simulate.solver import observe, solve
from pcos_twin.stability.cycles import ovulation_times, summarise_cycles


def test_free_testosterone_fraction_is_physiological():
    ft = float(free_testosterone(np.array(0.35), np.array(50.0)))  # pg/mL
    frac = ft / 350.0
    assert 0.008 < frac < 0.025
    assert float(free_testosterone(np.array(0.35), np.array(25.0))) > ft


def test_ovulation_detection_on_synthetic_progesterone():
    ts = np.linspace(0, 90, 361)
    p4 = 0.5 + 11 * np.clip(np.sin(2 * np.pi * (ts - 14) / 28), 0, None) ** 2
    times = ovulation_times(ts, p4)
    assert len(times) == 3
    assert np.allclose(np.diff(times), 28, atol=0.5)


@pytest.fixture(scope="module")
def reference_run():
    reg = ParameterRegistry.load()
    p = ParameterRegistry.to_jax(reg.build("healthy"))
    ts, ys = solve(p, 240.0, n_save=961)
    obs = {k: np.asarray(v) for k, v in observe(ts, ys, p).items()}
    return np.asarray(ts), obs


def test_reference_twin_has_regular_ovulatory_cycles(reference_run):
    ts, obs = reference_run
    cyc = summarise_cycles(ts, obs["P4"], 100.0, 240.0)
    assert cyc.n_ovulations >= 4
    assert 25.0 <= cyc.mean_cycle_length <= 32.0
    m = ts >= 100
    assert obs["P4"][m].max() > 8.0
    assert obs["LH"][m].max() > 25.0
    assert obs["lead_follicle_mm"][m].max() > 16.0
    assert obs["AFC_per_ovary"][m].mean() < 20.0


def test_combined_pcos_archetype_is_anovulatory_with_pcos_profile(reference_run):
    reg = ParameterRegistry.load()
    p = ParameterRegistry.to_jax(reg.build("pcos_combined"))
    ts, ys = solve(p, 240.0, n_save=961)
    ts = np.asarray(ts)
    obs = {k: np.asarray(v) for k, v in observe(ts, ys, p).items()}
    ref_ts, ref = reference_run
    m, mr = ts >= 150, ref_ts >= 150
    assert summarise_cycles(ts, obs["P4"], 150.0, 240.0).n_ovulations == 0
    assert obs["T"][m].mean() > 1.5 * ref["T"][mr].mean()
    assert obs["SHBG"][m].mean() < ref["SHBG"][mr].mean()
    assert obs["AMH"][m].mean() > 1.5 * ref["AMH"][mr].mean()
    assert obs["AFC_per_ovary"][m].mean() > ref["AFC_per_ovary"][mr].mean()


def test_cocp_suppresses_ovulation_during_treatment():
    from pcos_twin.stability.intervene import evaluate_regimens

    reg = ParameterRegistry.load()
    res = evaluate_regimens(reg.build("healthy"), [{"cocp": 1.0}], treatment_days=84.0, follow_up_days=84.0)
    r = res.results[0]
    assert r.on_treatment_ovulations == 0
    assert r.follow_up_ovulations >= 2
