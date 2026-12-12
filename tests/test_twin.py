from pathlib import Path

import pytest

from pcos_twin.identify.surrogate import Surrogate
from pcos_twin.identify.twin import identify_twin

SURROGATE = Path(__file__).resolve().parents[1] / "data" / "derived" / "surrogate.json"


@pytest.mark.skipif(not SURROGATE.exists(), reason="surrogate not built")
def test_posterior_moves_toward_insulin_resistant_pcos_labs():
    sur = Surrogate.load(SURROGATE)
    labs = {"T": 0.62, "SHBG": 31, "AMH": 8.5, "LH": 11, "FSH": 5.2, "insulin": 16, "glucose": 92,
            "AFC_per_ovary": 24}
    post = identify_twin(sur, labs, 82.0, 1.64, regular_cycles=False, num_warmup=200, num_samples=200)
    s = post.summary
    assert s["S_I"]["median"] < s["S_I"]["reference"]
    assert s["n_pool"]["median"] > s["n_pool"]["reference"]
    assert s["SHBG_max"]["prior_shrinkage"] > 0.3
    assert post.ovulatory_probability < 0.3
    assert post.diagnostics["divergences"] < 10
