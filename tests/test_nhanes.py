import numpy as np
import pandas as pd

from pcos_twin.data.nhanes import SampleDefinition, derive, weighted_quantiles


def test_weighted_quantiles_respect_weights():
    x = np.array([1.0, 2.0, 3.0])
    assert weighted_quantiles(x, np.array([1.0, 1.0, 1.0]), [0.5])[0] == 2.0
    assert weighted_quantiles(x, np.array([0.0001, 0.0001, 10.0]), [0.5])[0] > 2.9


def test_sample_definition_excludes_ineligible_women():
    base = dict(sex=2, age=30, period_past_12m=1, pregnant_now=2, pregnant_exam=2, breastfeeding=2,
                hysterectomy=2, ovaries_removed=2, hormonal_drug=False, T_ngdl=30.0, SHBG=50.0,
                w_phleb=1000.0, P4_ngdl=50.0, LH=5.0, FSH=5.0, glucose=90.0, insulin=8.0)
    rows = [base, {**base, "sex": 1}, {**base, "age": 50}, {**base, "period_past_12m": 2},
            {**base, "pregnant_now": 1}, {**base, "hormonal_drug": True}]
    df = derive(pd.DataFrame(rows))
    out = SampleDefinition().apply(df)
    assert len(out) == 1
    assert abs(out["T"].iloc[0] - 0.30) < 1e-9
