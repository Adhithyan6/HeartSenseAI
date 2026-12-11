import pytest

from heartsense_ml.prevent import PreventInputs, prevent_category, prevent_risk

# Worked example from the PREVENT paper (Table S25) as reproduced in the
# preventr R package documentation.
EXAMPLE = PreventInputs(age=50, sex="female", total_c=200, hdl_c=45, sbp=160,
                        diabetes=True, smoking=False, egfr=90, bmi=35,
                        bp_treated=True, statin=False)


@pytest.mark.parametrize("horizon,outcome,expected", [
    ("10yr", "total_cvd", 0.147),
    ("10yr", "ascvd", 0.092),
    ("10yr", "heart_failure", 0.081),
    ("10yr", "chd", 0.044),
    ("10yr", "stroke", 0.054),
    ("30yr", "total_cvd", 0.530),
    ("30yr", "ascvd", 0.354),
    ("30yr", "heart_failure", 0.390),
    ("30yr", "chd", 0.198),
    ("30yr", "stroke", 0.221),
])
def test_reference_example(horizon, outcome, expected):
    assert round(prevent_risk(EXAMPLE, horizon, outcome), 3) == pytest.approx(expected, abs=1e-3)


def test_age_out_of_range():
    with pytest.raises(ValueError):
        prevent_risk(PreventInputs(age=25, sex="male", total_c=200, hdl_c=50, sbp=120,
                                   diabetes=False, smoking=False))


def test_monotonic_in_sbp_and_smoking():
    base = dict(age=60, sex="male", total_c=210, hdl_c=45, diabetes=False)
    low = prevent_risk(PreventInputs(sbp=120, smoking=False, **base))
    high = prevent_risk(PreventInputs(sbp=160, smoking=False, **base))
    smoker = prevent_risk(PreventInputs(sbp=120, smoking=True, **base))
    assert high > low and smoker > low


def test_categories():
    assert prevent_category(0.03) == "Low"
    assert prevent_category(0.06) == "Borderline"
    assert prevent_category(0.10) == "Intermediate"
    assert prevent_category(0.25) == "High"
