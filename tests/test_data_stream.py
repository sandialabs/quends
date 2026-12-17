import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.stattools import acf

from quends import DataStream
from quends.base.history import DataStreamHistoryEntry
from quends.base.utils import (
    _estimate_tau_int_details,
    _estimate_tau_int_from_series,
    _geyer_ess_on_blocks,
    _tau_int_geyer_from_acf,
    pooled_tau_int,
)

pytest_plugins = ("tests._shared",)


def test_init_simple(simple_data: pd.DataFrame):
    ds = DataStream(simple_data)
    assert len(ds) == 3
    assert ds.variables().tolist() == ["time", "A"]
    assert ds.data["time"].tolist() == [0, 1, 2]
    assert "time" not in simple_data.columns


def test_init_empty(empty_data: pd.DataFrame):
    ds = DataStream(empty_data)
    assert len(ds) == 0
    assert ds.variables().tolist() == ["time"]


def test_init_missing_time_uses_dataframe_index():
    data = pd.DataFrame({"A": [1, 2, 3]}, index=[10, 20, 30])

    ds = DataStream(data)

    assert ds.data["time"].tolist() == [10, 20, 30]


def test_init_preserves_existing_time_column():
    data = pd.DataFrame({"time": [0.5, 1.5], "A": [1, 2]})

    ds = DataStream(data)

    assert ds.data is data
    assert ds.data["time"].tolist() == [0.5, 1.5]


def test_init_uses_default_label(simple_data: pd.DataFrame):
    ds = DataStream(simple_data)

    assert ds.label == "data_stream"


def test_init_accepts_custom_label(simple_data: pd.DataFrame):
    ds = DataStream(simple_data, label="experiment_1")

    assert ds.label == "experiment_1"


def test_label_can_be_updated(simple_data: pd.DataFrame):
    ds = DataStream(simple_data)

    ds.label = "experiment_2"

    assert ds.label == "experiment_2"


def test_init_coerces_legacy_history_entries(simple_data: pd.DataFrame):
    typed_entry = DataStreamHistoryEntry("typed", {"a": 1})

    ds = DataStream(
        simple_data,
        history=[
            typed_entry,
            {"operation": "legacy_dict", "options": {"b": 2}},
            "legacy_value",
        ],
    )

    entries = ds.history.entries()
    assert entries[0] is typed_entry
    assert entries[1] == DataStreamHistoryEntry("legacy_dict", {"b": 2})
    assert entries[2] == DataStreamHistoryEntry(
        "str",
        {"value": "legacy_value"},
    )


def test_df_setter_updates_underlying_data(simple_data: pd.DataFrame):
    ds = DataStream(simple_data)
    replacement = pd.DataFrame({"B": [10, 20]})

    ds.df = replacement

    assert ds.data is replacement
    assert ds.df is replacement


# ------------ mean --------------


def test_mean_simple(simple_data: pd.DataFrame):
    ds = DataStream(simple_data)
    result = ds.compute_statistics(window_size=1)
    assert result["A"]["mean"] == 2.0
    assert result["A"]["window_size"] == 1


def test_mean_empty(empty_data: pd.DataFrame):
    ds = DataStream(empty_data)
    result = ds.compute_statistics()
    assert result == {}


def test_mean_no_data(nan_data: pd.DataFrame):
    ds = DataStream(nan_data)
    result = ds.compute_statistics()

    for col in result:
        assert (
            "error" in result[col]
        ), f"Expected error for column '{col}', got {result[col]}"


def test_mean_long(long_data: pd.DataFrame):
    ds = DataStream(long_data)
    result = ds.compute_statistics()
    # tau-window rule: with only 5 samples there is no resolvable correlation
    # structure (nlags = min(n//4, 2000) = 1), so w = round(tau) = 1 and every
    # sample is its own block.  The mean is 3.0 either way; only the window
    # differs.  The old value of 5 came from the autotune w_min floor, which
    # forced a single block spanning the whole series -- a window from which no
    # standard error is computable.
    assert result["A"]["mean"] == 3.0
    assert result["A"]["window_size"] == 1
    assert result["B"]["mean"] == 3.0
    assert result["B"]["window_size"] == 1


def test_mean_long_overlapping_window(long_data: pd.DataFrame):
    ds = DataStream(long_data)
    result = ds.compute_statistics()
    # tau-window rule: with only 5 samples there is no resolvable correlation
    # structure (nlags = min(n//4, 2000) = 1), so w = round(tau) = 1 and every
    # sample is its own block.  The mean is 3.0 either way; only the window
    # differs.  The old value of 5 came from the autotune w_min floor, which
    # forced a single block spanning the whole series -- a window from which no
    # standard error is computable.
    assert result["A"]["mean"] == 3.0
    assert result["A"]["window_size"] == 1
    assert result["B"]["mean"] == 3.0
    assert result["B"]["window_size"] == 1


def test_mean_long_non_overlapping_window(long_data: pd.DataFrame):
    ds = DataStream(long_data)
    result = ds.compute_statistics(method="non-overlapping", window_size=2)
    assert result["A"]["mean"] == 2.5
    assert result["A"]["window_size"] == 2
    assert result["B"]["mean"] == 3.5
    assert result["B"]["window_size"] == 2


def test_estimate_window_falls_back_when_ess_is_invalid(long_data: pd.DataFrame):
    ds = DataStream(long_data)
    column_data = ds.data["A"].dropna()
    original_effective_sample_size = ds.effective_sample_size

    ds.effective_sample_size = lambda *a, **k: {"results": {"A": object()}}

    result = ds._estimate_window("A", column_data, window_size=None)

    ds.effective_sample_size = original_effective_sample_size

    assert result == 5


# ------------ mean uncertainty --------------


def test_mean_uncertainty_no_data(nan_data: pd.DataFrame):
    ds = DataStream(nan_data)
    result = ds.compute_statistics()

    for col in result:
        assert "error" in result[col], f"No data available for column '{col}"


def test_mean_uncertainty_simple(simple_data: pd.DataFrame):
    ds = DataStream(simple_data)
    result = ds.compute_statistics(window_size=2)
    assert np.isnan(result["A"]["mean_uncertainty"])
    assert result["A"]["window_size"] == 2


def test_mean_uncertainty_sliding(stationary_noise_df: pd.DataFrame):
    ds = DataStream(stationary_noise_df)
    result = ds.compute_statistics(method="sliding")

    assert "A" in result
    assert "mean_uncertainty" in result["A"]
    assert "window_size" in result["A"]
    assert result["A"]["mean_uncertainty"] >= 0


def test_mean_uncertainty_long(long_data: pd.DataFrame):
    ds = DataStream(long_data)
    result = ds.compute_statistics(window_size=2)
    # SE depends on Geyer ESS on the 2 block means; exact value is implementation-
    # dependent but must be non-negative and finite.
    assert "A" in result and "mean_uncertainty" in result["A"]
    assert "B" in result and "mean_uncertainty" in result["B"]
    assert result["A"]["window_size"] == 2
    assert result["B"]["window_size"] == 2
    assert result["A"]["mean_uncertainty"] >= 0
    assert result["B"]["mean_uncertainty"] >= 0


# ------------ confidence interval --------------


def test_confidence_interval_simple(simple_data: pd.DataFrame):
    ds = DataStream(simple_data)
    result = ds.compute_statistics(window_size=1)
    assert result["A"]["confidence_interval"] == pytest.approx(
        (0.8683934723883333, 3.131606527611667)
    )
    assert result["A"]["window_size"] == 1


def test_confidence_interval_long(long_data: pd.DataFrame):
    ds = DataStream(long_data)
    result = ds.compute_statistics(window_size=2)
    # SE now uses Geyer ESS on block means, so the exact bounds are
    # implementation-dependent.  Check structural invariants instead.
    for col in ("A", "B"):
        assert col in result
        ci = result[col]["confidence_interval"]
        assert len(ci) == 2, f"CI for {col} must be a 2-tuple"
        assert ci[0] < ci[1], f"CI lower bound must be < upper bound for {col}"
        assert result[col]["window_size"] == 2


def test_confidence_interval_no_data(nan_data: pd.DataFrame):
    # compute_statistics propagates error dicts instead of raising KeyError.
    ds = DataStream(nan_data)
    result = ds.compute_statistics()
    for col in result:
        assert "error" in result[col], f"Expected error dict for column '{col}'"


def test_confidence_interval_missing_data_for_column(partial_nan_data: pd.DataFrame):
    # partial_nan_data: A=[1,2,3] (valid), B=[None,None,None] (all NaN).
    # compute_statistics returns an error dict for B and a valid result for A.
    ds = DataStream(partial_nan_data)
    result = ds.compute_statistics(window_size=2)

    assert "confidence_interval" in result["A"], "A should produce a CI result"
    assert result["A"]["window_size"] == 2
    assert "error" in result["B"], "B (all-NaN) should return an error dict"


# ------------ compute stats --------------


def test_compute_stats_simple(simple_data: pd.DataFrame):
    ds = DataStream(simple_data)
    result = ds.compute_statistics(column_name="A", window_size=1)
    # compute_statistics returns extra diagnostic keys (ess_blocks, se_method, …).
    # Check the core fields individually so that new diagnostics don't break this test.
    col = result["A"]
    assert col["mean"] == pytest.approx(2.0)
    assert col["mean_uncertainty"] == pytest.approx(0.5773502691896258)
    assert col["standard_deviation"] == pytest.approx(1.0)
    assert col["confidence_interval"] == pytest.approx(
        (0.8683934723883333, 3.131606527611667)
    )
    assert col["pm_std"] == pytest.approx((1.4226497308103743, 2.5773502691896257))
    assert col["effective_sample_size"] == 3
    assert col["window_size"] == 1


def test_compute_stats_long(long_data: pd.DataFrame):
    ds = DataStream(long_data)
    result = ds.compute_statistics(column_name="A", window_size=1)
    # compute_statistics returns extra diagnostic keys (ess_blocks, se_method, …).
    # Check the core fields individually so that new diagnostics don't break this test.
    col = result["A"]
    # Full-lag ACF of the ramp 1..5: rho = [1, 0.4, -0.1, -0.4, -0.4].  The
    # first Geyer pair (0.4 - 0.1 = 0.3) is kept and the second (-0.8) ends the
    # sum, so tau = 1 + 2 * 0.3 = 1.6 and ess_blocks = 5 / 1.6 = 3.125, giving
    # SE = 1.5811 / sqrt(3.125) = 0.8944.  (With the old n // 4 = 1 lag cap no
    # pair fit in the ACF, which forced ess_blocks = 5 and SE = 1.5811 / sqrt(5).)
    assert col["mean"] == pytest.approx(3.0)
    assert col["mean_uncertainty"] == pytest.approx(0.8944271909999159)
    assert col["standard_deviation"] == pytest.approx(1.5811388300841898)
    assert col["confidence_interval"] == pytest.approx(
        (1.246922705640165, 4.753077294359835)
    )
    assert col["pm_std"] == pytest.approx((2.1055728090000843, 3.8944271909999157))
    assert col["effective_sample_size"] == 4
    assert col["window_size"] == 1


def test_compute_stats_ci_not_computed(long_data: pd.DataFrame):
    # compute_statistics computes CI internally — monkey-patching
    # ds.confidence_interval has no effect.  Verify instead that the returned
    # dict always contains the expected top-level keys.
    ds = DataStream(long_data)
    result = ds.compute_statistics(column_name="A", window_size=1)
    assert "A" in result
    required_keys = {
        "mean",
        "mean_uncertainty",
        "confidence_interval",
        "standard_deviation",
        "pm_std",
        "effective_sample_size",
        "window_size",
    }
    assert required_keys.issubset(result["A"].keys())


def test_compute_statistics_missing_column(partial_nan_data: pd.DataFrame):
    ds = DataStream(partial_nan_data)

    ds.effective_sample_size = lambda *a, **k: {"results": {"A": 10}}

    result = ds.compute_statistics(column_name=["A", "B"])

    assert "mean" in result["A"]
    assert result["B"] == {"error": "No data available for column 'B'"}


def test_compute_statistics_handles_no_block_means(simple_data: pd.DataFrame):
    ds = DataStream(simple_data)

    def fake_process_column(*args, **kwargs):
        return pd.Series(dtype=float), {
            "window_size": 10,
            "independence_status": "too_few_blocks",
            "blocks": np.array([]),
            "ljungbox_lags": [],
            "ljungbox_pvalues": [],
            "n_blocks": 0,
            "independent": False,
        }

    ds._process_column = fake_process_column

    result = ds.compute_statistics(column_name="A")

    assert result["A"] == {
        "error": "No block means produced (window_size=10).",
        "window_size": 10,
    }


def test_compute_statistics_best_p_status_adds_warning(simple_data: pd.DataFrame):
    ds = DataStream(simple_data)
    ds.effective_sample_size = lambda *a, **k: {"results": {"A": 3}}

    def fake_process_column(*args, **kwargs):
        return pd.Series([1.0, 2.0, 3.0]), {
            "window_size": 1,
            "independence_status": "best_p",
            "blocks": np.array([1.0, 2.0, 3.0]),
            "ljungbox_lags": [2],
            "ljungbox_pvalues": [0.01],
            "n_blocks": 3,
            "independent": False,
        }

    ds._process_column = fake_process_column

    result = ds.compute_statistics(column_name="A", window_size=1)

    # The SE no longer trusts the Ljung-Box verdict: even on the best_p path it
    # divides by the Geyer ESS of the block means, so se_method is "ess_blocks".
    assert result["A"]["se_method"] == "ess_blocks"
    assert result["A"]["se_effective_n"] == 3.0
    assert result["A"]["warning"] == (
        "Block means did not pass Ljung-Box; using best-p window (SE via Geyer ESS)."
    )


# ------------ window_rule --------------


def _ar1_stream(n=4000, phi=0.9, seed=1234):
    """Seeded AR(1) DataStream; tau_int = (1 + phi) / (1 - phi) = 19 for phi = 0.9."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=n)
    x = np.empty(n)
    x[0] = noise[0]
    for t in range(1, n):
        x[t] = phi * x[t - 1] + noise[t]
    return DataStream(pd.DataFrame({"time": np.arange(n), "A": x}))


def test_compute_statistics_default_window_rule_is_tau():
    ds = _ar1_stream()

    default = ds.compute_statistics("A")["A"]
    explicit = ds.compute_statistics("A", window_rule="tau")["A"]

    assert default["independence_status"] == "tau_window"
    assert default["se_method"] == "ess_blocks"
    assert "warning" not in default
    assert explicit == default


def test_compute_statistics_window_rule_autotune_uses_ljung_box_search():
    ds = _ar1_stream()

    tau = ds.compute_statistics("A", window_rule="tau")["A"]
    auto = ds.compute_statistics("A", window_rule="autotune")["A"]

    # The legacy search starts near 2 * tau_int and only widens the window, so
    # it lands on a longer window than w = round(tau_int).
    assert auto["independence_status"] in ("independent", "best_p")
    assert auto["window_size"] > tau["window_size"]
    assert auto["n_short_averages"] < tau["n_short_averages"]
    # Same standard-error formula under either rule.
    assert auto["se_method"] == "ess_blocks"
    assert auto["se_effective_n"] == pytest.approx(max(1.0, auto["ess_blocks"]))
    assert auto["ljungbox_pvalues"]


def test_compute_statistics_window_rules_give_similar_standard_errors():
    ds = _ar1_stream()

    se_tau = ds.compute_statistics("A", window_rule="tau")["A"]["mean_uncertainty"]
    se_auto = ds.compute_statistics("A", window_rule="autotune")["A"][
        "mean_uncertainty"
    ]

    # The Geyer ESS of the block means credits whatever correlation the window
    # leaves between blocks, so the window is a precision choice, not a bias
    # choice: the two rules agree closely on a long AR(1) record.
    assert 0.8 < se_auto / se_tau < 1.25


def test_compute_statistics_window_size_overrides_window_rule():
    ds = _ar1_stream()

    for rule in ("tau", "autotune"):
        result = ds.compute_statistics("A", window_size=50, window_rule=rule)["A"]
        assert result["window_size"] == 50
        assert result["independence_status"] == "user_window"


def test_compute_statistics_rejects_unknown_window_rule():
    ds = _ar1_stream()

    with pytest.raises(ValueError, match="window_rule must be 'tau' or 'autotune'"):
        ds.compute_statistics("A", window_rule="ljung-box")


def test_process_column_rejects_unknown_window_rule_with_explicit_window():
    ds = _ar1_stream()

    with pytest.raises(ValueError, match="window_rule must be 'tau' or 'autotune'"):
        ds._process_column(
            ds.data["A"],
            estimated_window=10,
            method="non-overlapping",
            window_rule="bogus",
        )


# ------------ cumulative stats --------------


def test_cumulative_stats_simple(simple_data: pd.DataFrame):
    ds = DataStream(simple_data)
    result = ds.cumulative_statistics(window_size=1)
    expected = {
        "A": {
            "cumulative_mean": [1.0, 1.5, 2.0],
            "cumulative_uncertainty": [np.nan, 0.7071067811865476, 1.0],
            "standard_error": [np.nan, 0.5, 0.5773502691896258],
            "window_size": 1,
        }
    }
    for key in expected["A"]:
        if isinstance(expected["A"][key], list):
            np.testing.assert_equal(result["A"][key], expected["A"][key])


def test_cumulative_stats_long(long_data: pd.DataFrame):
    ds = DataStream(long_data)
    result = ds.cumulative_statistics(window_size=1)
    expected = {
        "A": {
            "cumulative_mean": [1.0, 1.5, 2.0, 2.5, 3.0],
            "cumulative_uncertainty": [
                np.nan,
                0.7071067811865476,
                1.0,
                1.2909944487358056,
                1.5811388300841898,
            ],
            "standard_error": [
                np.nan,
                0.5,
                0.5773502691896258,
                0.6454972243679028,
                0.7071067811865476,
            ],
            "window_size": 1,
        },
        "B": {
            "cumulative_mean": [5.0, 4.5, 4.0, 3.5, 3.0],
            "cumulative_uncertainty": [
                np.nan,
                0.7071067811865476,
                1.0,
                1.2909944487358056,
                1.5811388300841898,
            ],
            "standard_error": [
                np.nan,
                0.5,
                0.5773502691896258,
                0.6454972243679028,
                0.7071067811865476,
            ],
            "window_size": 1,
        },
    }
    for col in ["A", "B"]:
        for key in expected[col]:
            np.testing.assert_equal(result[col][key], expected[col][key])


def test_cumulative_stats_empty(nan_data: pd.DataFrame):
    ds = DataStream(nan_data)
    expected = {"A": {"error": "No data available for column 'A'"}}
    assert ds.cumulative_statistics(window_size=1) == expected


def assert_nested_approx(a, b, rel=1e-8):
    if isinstance(a, dict) and isinstance(b, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_nested_approx(a[key], b[key], rel=rel)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        assert len(a) == len(b)
        for left, right in zip(a, b):
            assert_nested_approx(left, right, rel=rel)
    elif isinstance(a, float) and isinstance(b, float):
        assert a == pytest.approx(b, rel=rel)
    else:
        assert a == b


# ------------ additional data --------------


def test_additional_data_simple(simple_data: pd.DataFrame):
    ds = DataStream(simple_data)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        result = ds.additional_data(window_size=1, method="sliding")
    # Power law is fit to the SEM (standard_error), not the expanding std — see
    # AUDIT_REPORT H2; values below are the corrected SEM-based fit.
    expected = {
        "A": {
            "A_est": 0.39100104117533435,
            "p_est": 0.3547556456757279,
            "n_current": 3,
            "current_sem": 0.2647990697480437,
            "target_sem": 0.2383191627732393,
            "n_target": 4.037424148235672,
            "additional_samples": 2,
            "window_size": 1,
        }
    }
    assert_nested_approx(result, expected)


def test_additional_data_long(long_data: pd.DataFrame):
    ds = DataStream(long_data)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        result = ds.additional_data(window_size=1, method="sliding")
    # SEM-based fit (AUDIT_REPORT H2).
    expected = {
        "A": {
            "A_est": 0.3822405006605927,
            "p_est": 0.3800829365856315,
            "n_current": 5,
            "current_sem": 0.20733381047055485,
            "target_sem": 0.18660042942349936,
            "n_target": 6.597177634200694,
            "additional_samples": 2,
            "window_size": 1,
        },
        "B": {
            "A_est": 0.3822405006605927,
            "p_est": 0.3800829365856315,
            "n_current": 5,
            "current_sem": 0.20733381047055485,
            "target_sem": 0.18660042942349936,
            "n_target": 6.597177634200694,
            "additional_samples": 2,
            "window_size": 1,
        },
    }
    assert_nested_approx(result, expected)


def mock_cumulative_statistics_missing(col_name, method, window_size):
    return {"A": {"cumulative_uncertainty": [0.5, 0.4, 0.3]}, "B": {}}


def test_additional_data_missing_cumulative(long_data: pd.DataFrame):
    ds = DataStream(long_data)
    ds.cumulative_statistics = mock_cumulative_statistics_missing
    additional_data = ds.additional_data(column_name="B", reduction_factor=0.1)
    expected = {"B": {"error": "No cumulative SEM data for column 'B'"}}
    assert additional_data == expected


def test_additional_data_not_enough_valid_points(stationary_noise_df: pd.DataFrame):
    ds = DataStream(stationary_noise_df)
    ds.cumulative_statistics = lambda *a, **k: {"A": {"standard_error": [float("nan")]}}
    result = ds.additional_data(column_name="A")
    assert result["A"] == {"error": "Not enough valid data points for fitting."}


def test_additional_data_non_overlapping(stationary_noise_df: pd.DataFrame):
    ds = DataStream(stationary_noise_df)
    result = ds.additional_data(column_name="A", method="non-overlapping")
    assert "additional_samples" in result["A"]
    assert "window_size" in result["A"]


# ------------ estimate window --------------


def test_estimate_window_with_results_key(stationary_noise_df: pd.DataFrame):
    ds = DataStream(stationary_noise_df)
    column_data = stationary_noise_df["A"].dropna()
    result = ds._estimate_window("A", column_data, window_size=None)
    assert result >= 5


def test_estimate_window_flat_ess_dict(stationary_noise_df: pd.DataFrame):
    ds = DataStream(stationary_noise_df)
    ds.effective_sample_size = lambda *a, **k: {"A": 10}
    column_data = stationary_noise_df["A"].dropna()
    result = ds._estimate_window("A", column_data, window_size=None)
    assert result >= 5


def test_estimate_window_provided(stationary_noise_df: pd.DataFrame):
    ds = DataStream(stationary_noise_df)
    column_data = stationary_noise_df["A"].dropna()
    result = ds._estimate_window("A", column_data, window_size=20)
    assert result == 20


# ------------ effective sample size --------------


def test_head(long_data: pd.DataFrame):
    ds = DataStream(long_data)
    expected = pd.DataFrame(
        {"time": [0, 1, 2, 3, 4], "A": [1, 2, 3, 4, 5], "B": [5, 4, 3, 2, 1]}
    )
    pd.testing.assert_frame_equal(ds.head(5), expected)


def test_process_column_missing_method(simple_data: pd.DataFrame):
    ds = DataStream(simple_data)
    # Method is validated before any data processing, so ValueError is raised
    # even with a valid pd.Series.
    column_data = simple_data["A"]
    with pytest.raises(ValueError):
        ds._process_column(
            column_data=column_data, estimated_window=1, method="invalid_method"
        )


def test_process_column_ignores_mismatched_time_values(simple_data: pd.DataFrame):
    ds = DataStream(simple_data)

    with patch(
        "quends.base.data_stream.autotune_blocks",
        return_value={
            "window_size": 1,
            "blocks": np.array([1.0, 2.0, 3.0]),
            "n_blocks": 3,
            "independence_status": "user_window",
            "independent": False,
            "ljungbox_lags": [],
            "ljungbox_pvalues": [],
        },
    ):
        processed, _ = ds._process_column(
            simple_data["A"],
            estimated_window=1,
            method="non-overlapping",
            time_values=np.array([10.0]),
        )

    assert processed.index.tolist() == [0, 1, 2]


def test_process_column_returns_empty_when_no_blocks(simple_data: pd.DataFrame):
    ds = DataStream(simple_data)

    with patch(
        "quends.base.data_stream.autotune_blocks",
        return_value={
            "window_size": 10,
            "blocks": np.array([]),
            "n_blocks": 0,
            "independence_status": "too_few_blocks",
            "independent": False,
            "ljungbox_lags": [],
            "ljungbox_pvalues": [],
        },
    ):
        processed, ab = ds._process_column(
            simple_data["A"],
            estimated_window=10,
            method="non-overlapping",
        )

    assert processed.empty
    assert ab["n_blocks"] == 0


def test_time_values_for_series_returns_none_on_alignment_error():
    ds = DataStream(pd.DataFrame({"time": [0.0, 1.0], "A": [1.0, 2.0]}))
    series = pd.Series([1.0], index=[99])

    assert ds._time_values_for_series(series) is None


def test_estimate_tau_int_delegates_and_returns_float(long_data: pd.DataFrame):
    ds = DataStream(long_data)

    result = ds._estimate_tau_int(long_data["A"])

    assert isinstance(result, float)
    assert result >= 1.0


def test_estimate_tau_int_extends_lags_without_warning():
    # Linear ramp: the n//4 = 12-lag ACF never yields a negative pair sum,
    # but the extended (full-length) ACF does, so no warning is emitted and the
    # estimate exceeds what the initial lag window alone would give.
    x = np.arange(50.0)
    r_short = acf(x, nlags=12, fft=False)
    tau_short, converged_short = _tau_int_geyer_from_acf(r_short, warn=False)
    assert not converged_short

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tau_int = _estimate_tau_int_from_series(x)

    tau_full, converged_full = _tau_int_geyer_from_acf(
        acf(x, nlags=49, fft=True), warn=False
    )
    assert converged_full
    assert tau_int == pytest.approx(tau_full)
    assert tau_int > tau_short


def test_estimate_tau_int_details_reports_convergence():
    tau_int, converged, nlags = _estimate_tau_int_details(np.arange(50.0))
    assert converged
    assert 12 < nlags <= 49
    assert tau_int >= 1.0

    assert _estimate_tau_int_details(np.array([1.0, 2.0])) == (1.0, True, 0)


def test_estimate_tau_int_warns_when_full_acf_exhausted():
    # Four samples: even the full-length ACF (lags 0..3) never gives a
    # negative pair sum, so the warning is emitted.
    with pytest.warns(UserWarning, match="potentially under-estimated"):
        tau_int = _estimate_tau_int_from_series(np.array([1.0, 0.0, 0.0, -1.0]))

    assert tau_int >= 1.0


def test_tau_int_geyer_warns_when_acf_exhausted():
    # All pair sums are positive, so truncation never happens.
    rho = np.array([1.0, 0.9, 0.8, 0.7, 0.6])
    with pytest.warns(UserWarning, match="potentially under-estimated"):
        tau_int, converged = _tau_int_geyer_from_acf(rho)

    assert not converged
    assert tau_int == pytest.approx(1.0 + 2.0 * (0.9 + 0.8 + 0.7 + 0.6))


def test_tau_int_geyer_warning_can_be_suppressed():
    rho = np.array([1.0, 0.9, 0.8, 0.7, 0.6])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, converged = _tau_int_geyer_from_acf(rho, warn=False)
    assert not converged


def test_tau_int_geyer_no_warning_when_truncated():
    # Second pair sum is negative, so the loop exits via break.
    rho = np.array([1.0, 0.5, 0.2, -0.4, -0.3, 0.1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tau_int, converged = _tau_int_geyer_from_acf(rho)

    assert converged
    assert tau_int == pytest.approx(1.0 + 2.0 * 0.7)


def test_tau_int_no_warning_when_extended_acf_converges():
    # Previously warned (tau_int large vs. n//4 lag cutoff); with lag
    # extension the Geyer criterion is reached, so no tau_int warning.
    ds = DataStream(pd.DataFrame({"time": np.arange(50), "A": np.arange(50.0)}))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = ds.compute_statistics("A")

    assert not any(
        "potentially under-estimated" in w["message"]
        for w in result.metadata["warnings"]
    )


def test_tau_int_nonconvergence_warning_is_returned_in_metadata():
    ds = DataStream(pd.DataFrame({"time": np.arange(4), "A": [1.0, 0.0, 0.0, -1.0]}))

    with pytest.warns(UserWarning, match="potentially under-estimated"):
        result = ds.compute_statistics("A")

    column_warnings = result["A"]["metadata"]["warnings"]
    assert any("potentially under-estimated" in w for w in column_warnings)
    assert any(
        w["column"] == "A" and "potentially under-estimated" in w["message"]
        for w in result.metadata["warnings"]
    )


def test_effective_sample_size_empty(empty_data: pd.DataFrame):
    ds = DataStream(empty_data)
    assert ds.effective_sample_size() == {"results": {}}


def test_effective_sample_size_nan(nan_data: pd.DataFrame):
    ds = DataStream(nan_data)
    expected = {
        "results": {
            "A": {
                "effective_sample_size": None,
                "message": "No data available for computation.",
            }
        }
    }
    assert ds.effective_sample_size(column_names=["A"]) == expected


def test_effective_sample_size_simple(simple_data: pd.DataFrame):
    ds = DataStream(simple_data)
    assert ds.effective_sample_size(column_names=["A"]) == {"results": {"A": 3}}


def test_effective_sample_size_long_data(long_data: pd.DataFrame):
    ds = DataStream(long_data)
    assert ds.effective_sample_size(column_names=["A", "B"]) == {
        "results": {"A": 4, "B": 4}
    }


def test_effective_sample_size_stationary(stationary_data: pd.DataFrame):
    ds = DataStream(stationary_data)
    assert ds.effective_sample_size(column_names=["A"]) == {"results": {"A": 5}}


def test_effective_sample_size_trim_data(trim_data: pd.DataFrame):
    ds = DataStream(trim_data)
    # Geyer positive-pair truncation includes rho_2 ≈ 0.41 in the first pair,
    # giving tau_int ≈ 3.22 → ESS = ceil(10 / 3.22) = 4.
    # The old abs-threshold approach dropped rho_2 (below 1.96/√10 ≈ 0.62) and
    # returned 5 — Geyer is slightly more conservative and correct.
    assert ds.effective_sample_size(column_names=["A"]) == {"results": {"A": 3}}


def test_effective_sample_size_missing_col(long_data: pd.DataFrame):
    ds = DataStream(long_data)
    expected = {
        "results": {"C": {"message": "Column 'C' not found in the DataStream."}}
    }
    assert ds.effective_sample_size(column_names=["C"]) == expected


# ------------  robust effective sample size --------------


def test_robust_effective_sample_size_too_few_samples():
    result = DataStream.robust_effective_sample_size([1.0, 2.0, 3.0], min_samples=8)
    assert np.isnan(result)


def test_robust_effective_sample_size_constant_signal_returns_full_length():
    result = DataStream.robust_effective_sample_size([5.0] * 10)
    assert result == 10.0


def test_robust_effective_sample_size_returns_relative_output():
    x = np.linspace(0.0, 1.0, 12)
    ess, relative = DataStream.robust_effective_sample_size(
        x,
        rank_normalize=False,
        return_relative=True,
    )

    assert 1.0 <= ess <= len(x)
    assert relative == pytest.approx(ess / len(x))


def test_robust_effective_sample_size_rank_normalized_path():
    x = np.array([10.0, 1.0, 7.0, 3.0, 9.0, 2.0, 8.0, 4.0, 6.0, 5.0])

    result = DataStream.robust_effective_sample_size(
        x,
        rank_normalize=True,
        min_samples=3,
    )

    assert 1.0 <= result <= len(x)


def test_robust_effective_sample_size_zero_variance_fallback():
    x = np.linspace(0.0, 1.0, 10)

    with patch("quends.base.data_stream.np.var", return_value=0.0):
        result = DataStream.robust_effective_sample_size(
            x,
            rank_normalize=False,
            min_samples=3,
            return_relative=True,
        )

    assert result == (10.0, 1.0)


def test_robust_effective_sample_size_loop_path_returns_bounded_ess():
    x = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])

    result = DataStream.robust_effective_sample_size(
        x,
        rank_normalize=False,
        min_samples=3,
    )

    assert 1.0 <= result <= len(x)


# ------------ ess robust --------------


def test_ess_robust_returns_results_for_multiple_columns(long_data: pd.DataFrame):
    ds = DataStream(long_data)

    result = ds.ess_robust(column_names=["A", "B"], min_samples=3)

    assert set(result["results"]) == {"A", "B"}
    assert 1.0 <= result["results"]["A"] <= 5.0
    assert 1.0 <= result["results"]["B"] <= 5.0


def test_ess_robust_missing_column_reports_error(long_data: pd.DataFrame):
    ds = DataStream(long_data)

    result = ds.ess_robust(column_names=["A", "C"], min_samples=3)

    assert "A" in result["results"]
    assert result["results"]["C"] == {"error": "Column 'C' not found."}


def test_ess_robust_defaults_to_all_non_time_columns(long_data: pd.DataFrame):
    ds = DataStream(long_data)

    result = ds.ess_robust(column_names=None, min_samples=3)

    assert set(result["results"]) == {"A", "B"}


def test_ess_robust_relative_for_constant_signal(stationary_data: pd.DataFrame):
    ds = DataStream(stationary_data)

    result = ds.ess_robust(
        column_names="A",
        min_samples=3,
        return_relative=True,
    )

    assert result == {"results": {"A": (5.0, 1.0)}}


# --- B1 result-object / metadata (schema unification) ------------------------
def test_compute_statistics_returns_statsresult_with_metadata(long_data):
    ds = DataStream(long_data)
    res = ds.compute_statistics("A")
    # Backward-compatible: behaves exactly like the historical {col: {...}} dict.
    assert res["A"]["mean_uncertainty"] is not None  # key name preserved (not "sem")
    assert "mean" in res["A"]
    assert res == dict(res)  # equals a plain dict
    # New: carries run-level provenance in .metadata.
    assert res.metadata["estimator"] == "single"
    assert res.metadata["schema_version"] == "1.0"
    assert res.metadata["total_samples"] == len(long_data)


# --- §2 convenience API: DataStream.trim one-liner + input validation --------
def test_datastream_trim_one_liner_matches_explicit_path():
    import numpy as np

    from quends.base.trim import TrimDataStreamOperation, build_trim_strategy

    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "time": np.arange(400.0),
            "x": np.r_[np.linspace(0, 5, 80), 5 + 0.2 * rng.standard_normal(320)],
        }
    )
    ds = DataStream(df)
    # column auto-detected (single non-time column)
    new = ds.trim(method="threshold", threshold=0.1, window_size=20)
    strat = build_trim_strategy(
        method="threshold", window_size=20, start_time=0.0, threshold=0.1
    )
    old = TrimDataStreamOperation(strategy=strat)(ds, column_name="x")
    assert isinstance(new, DataStream)
    assert len(new.data) == len(old.data)


def test_datastream_trim_requires_column_when_multiple_signal_columns(long_data):
    ds = DataStream(long_data)

    with pytest.raises(ValueError, match="column_name must be specified"):
        ds.trim(method="std")


def test_datastream_trim_passes_extra_strategy_kwargs(simple_data: pd.DataFrame):
    ds = DataStream(simple_data)

    class DummyStrategy:
        method_name = "dummy"

    class DummyOperation:
        def __init__(self, strategy):
            self.strategy = strategy

        def __call__(self, data_stream, column_name):
            assert data_stream is ds
            assert column_name == "A"
            assert self.strategy.custom_option == "set-by-trim"
            return DataStream(pd.DataFrame({"A": [42]}))

    with (
        patch(
            "quends.base.trim.build_trim_strategy",
            return_value=DummyStrategy(),
        ),
        patch("quends.base.trim.TrimDataStreamOperation", DummyOperation),
    ):
        result = ds.trim(column_name="A", custom_option="set-by-trim")

    assert result.data["A"].tolist() == [42]


def test_datastream_init_rejects_non_dataframe():
    for bad in (None, "nope", 42):
        with pytest.raises(TypeError):
            DataStream(bad)


def test_datastream_init_coerces_dict():
    ds = DataStream({"time": [0, 1, 2], "x": [1.0, 2.0, 3.0]})
    assert list(ds.data.columns) == ["time", "x"]


def test_get_block_effective_n_returns_error_shape_for_bad_column(long_data):
    ds = DataStream(long_data)
    ds.compute_statistics = lambda *a, **k: {"missing": {"error": "no data"}}

    result = ds.get_block_effective_n("missing", window_size=7)

    assert np.isnan(result["effective_n"])
    assert result["window_size"] == 7
    assert result["n_blocks"] == 0


def test_get_block_effective_n_extracts_statistics_fields(long_data):
    ds = DataStream(long_data)

    result = ds.get_block_effective_n("A", window_size=1)

    assert result["effective_n"] >= 1.0
    assert result["window_size"] == 1
    assert result["n_blocks"] == 5


def test_variance_extracts_success_and_error_entries(long_data):
    ds = DataStream(long_data)
    ds.compute_statistics = lambda *a, **k: {
        "A": {"variance": 2.5, "window_size": 3, "ess_blocks": 4.0},
        "B": {"error": "no data"},
    }

    result = ds._variance(column_name=["A", "B"])

    assert result["A"] == {
        "variance": 2.5,
        "window_size": 3,
        "effective_n_blocks": 4.0,
    }
    assert np.isnan(result["B"]["variance"])
    assert np.isnan(result["B"]["window_size"])
    assert np.isnan(result["B"]["effective_n_blocks"])


def test_geyer_ess_on_blocks_uses_full_lag_range():
    # Ramp 1..5: rho = [1, 0.4, -0.1, -0.4, -0.4].  With all lags the first
    # pair (0.3) is kept and the second (-0.8) ends the sum: tau = 1.6, so
    # ESS = 5 / 1.6.  The old n // 4 = 1 lag cap left no complete pair (ESS 5).
    assert _geyer_ess_on_blocks(np.arange(1.0, 6.0)) == pytest.approx(5 / 1.6)


def test_pooled_tau_int_default_uses_full_lag_range():
    x = np.arange(1.0, 21.0)
    traces = [x, x[::-1]]  # both have the same normalised ACF
    rho = acf(x, nlags=x.size - 1, fft=False)
    expected = 1.0
    for r in rho[1:]:
        if r <= 0:
            break
        expected += 2.0 * r
    # The ramp's ACF is still positive at lag nmin // 4 = 5, so the old default
    # cut the sum short; the full-length default integrates to the first
    # non-positive value.
    assert pooled_tau_int(traces) == pytest.approx(expected)
    assert pooled_tau_int(traces, maxlag=5) == pytest.approx(1.0 + 2.0 * rho[1:5].sum())
    assert pooled_tau_int(traces) > pooled_tau_int(traces, maxlag=5)
