from pcos_twin.reports.report import build_report, grounding_check


def test_grounding_check_flags_invented_numbers():
    facts = {"lock_in_score": 0.67, "regime": "bistable", "basin_fraction_ovulatory": 0.25}
    assert grounding_check("The lock-in score was 0.67 and 25% of states cycled.", facts) == []
    assert grounding_check("Metformin 1500 mg restores ovulation in 80% of women.", facts) == ["1500", "80"]


def test_template_report_without_llm():
    out = build_report("lockin", {"lock_in": 0.5, "regime": "bistable", "basin_fraction": 0.4,
                                  "own_attractor_ovulatory": False}, provider="none")
    assert out["narrative"] is None
    assert "0.5" in out["template"] and "bistable" in out["template"]
    assert "Research prototype" in out["template"]
