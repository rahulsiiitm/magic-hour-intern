from scripts.benchmark.evaluate_production_profiles import AXES, score_axes, summarize


def test_profile_evaluation_scores_each_axis_independently():
    sample = {f"expected_{axis}": axis for axis in AXES}
    actual = {axis: axis for axis in AXES}
    actual["tone"] = "different"

    matches = score_axes(sample, actual)
    summary = summarize([{"axis_matches": matches}])

    assert matches["primary_format"] is True
    assert matches["tone"] is False
    assert summary["primary_format"]["accuracy"] == 1.0
    assert summary["tone"]["accuracy"] == 0.0
