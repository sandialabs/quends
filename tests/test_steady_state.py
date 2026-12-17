"""Tests for :mod:`quends.steady_state` (DP / suffix / terminal / MSER detectors).

Lettered groups follow the extension specification (A–L); the remaining
classes cover the cost interface, result types, serialization and the
DataStream / Ensemble / CLI integration.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
import pandas as pd
import pytest

import quends
from quends import (
    DataStream,
    DynamicProgrammingTrimStrategy,
    Ensemble,
    build_trim_strategy,
)
from quends.base.trim import QuantileTrimStrategy, TrimDataStreamOperation
from quends.steady_state import (
    COMPOSITE_ALIASES,
    COMPOSITE_PRESETS,
    COST_REGISTRY,
    STATUS_ACCEPTED,
    STATUS_CANDIDATE_ONLY,
    STATUS_INSUFFICIENT_DATA,
    STATUS_NO_ADMISSIBLE,
    STATUS_REJECTED,
    ARCost,
    AutocorrelationInfo,
    GaussianCost,
    HuberCost,
    KernelCost,
    L2Cost,
    LinearTrendCost,
    PolynomialTrendCost,
    SteadyStateResult,
    build_segment_cost,
    compute_suffix_diagnostics,
    detect_steady_state,
    detect_steady_state_suffix,
    detect_terminal_segment_dp,
    estimate_autocorrelation,
    locate_and_validate,
    mser,
    mser_curve,
    penalty_value,
    resolve_block_width,
    resolve_objective,
    result_to_dict,
    result_to_json,
    results_to_dataframe,
    results_to_records,
    segment_dynamic_programming,
    select_candidate,
)
from quends.steady_state import suffix as suffix_mod
from quends.steady_state import (
    validate_steady_state,
)
from quends.steady_state.costs import huber_rho, robust_noise_variance


# --------------------------------------------------------------------------- #
# synthetic signals
# --------------------------------------------------------------------------- #
def ar1(n, phi, seed, mu=0.0, sigma=1.0):
    rng = np.random.default_rng(seed)
    e = rng.normal(scale=sigma, size=n)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x + mu


def two_level(seed=0, n1=300, n2=300, delta=5.0):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.normal(0, 1, n1), rng.normal(delta, 1, n2)])


def exp_transient(seed=3, n=1200, amp=5.0, tau=80.0, phi=0.6):
    t = np.arange(n)
    return amp * np.exp(-t / tau) + ar1(n, phi, seed)


# --------------------------------------------------------------------------- #
# A. two-level piecewise constant
# --------------------------------------------------------------------------- #
class TestA_TwoLevel:
    def test_l2_recovers_breakpoint(self):
        r = segment_dynamic_programming(two_level(), "l2", n_segments=2)
        assert r.status == "ok"
        assert r.breakpoints == [300]
        assert r.n_segments == 2 and r.segments == [(0, 300), (300, 600)]
        assert r.last_segment_start == 300

    def test_gaussian_bic_selects_two_segments(self):
        # gaussian per-segment variance is unbounded below for tiny segments, so
        # a minimum segment size is required for K search (documented limitation)
        r = segment_dynamic_programming(
            two_level(), "gaussian", max_segments=5, penalty="bic", min_segment_size=10
        )
        assert r.n_segments == 2
        assert abs(r.breakpoints[0] - 300) <= 2
        assert set(r.metadata["k_search"]) == {1, 2, 3, 4, 5}

    def test_l2_bic_with_min_segment_size_selects_two(self):
        r = segment_dynamic_programming(
            two_level(), "l2", max_segments=5, penalty="bic", min_segment_size=20
        )
        assert r.n_segments == 2

    def test_breakpoint_times_reported(self):
        t = np.arange(600) * 0.25
        r = segment_dynamic_programming(two_level(), "l2", time=t, n_segments=2)
        assert r.breakpoint_times == [75.0]


# --------------------------------------------------------------------------- #
# B. variance shift
# --------------------------------------------------------------------------- #
class TestB_VarianceShift:
    def test_gaussian_finds_variance_change_l2_does_not(self):
        rng = np.random.default_rng(1)
        y = np.concatenate([rng.normal(0, 0.5, 300), rng.normal(0, 2.0, 300)])
        g = segment_dynamic_programming(y, "gaussian", n_segments=2).breakpoints[0]
        l2 = segment_dynamic_programming(y, "l2", n_segments=2).breakpoints[0]
        assert abs(g - 300) <= 15
        assert abs(g - 300) < abs(l2 - 300)


# --------------------------------------------------------------------------- #
# C. exponential approach with AR(1) noise
# --------------------------------------------------------------------------- #
class TestC_ExponentialTransient:
    # deterministic part 5*exp(-t/80) drops below the AR(1) noise SD (1.25) at t ~ 111
    NOISE_CROSSING = 111

    @pytest.mark.parametrize("seed", [100, 101, 102, 103])
    def test_suffix_fixed_count_blocks_is_after_transient_not_absurdly_late(self, seed):
        y = exp_transient(seed=seed)
        r = detect_steady_state_suffix(y, objective="core4_acf", n_blocks=20)
        assert r.status == STATUS_CANDIDATE_ONLY
        assert self.NOISE_CROSSING <= r.candidate_index <= 600

    def test_mser_lands_in_transient_tail(self):
        r = mser(exp_transient())
        assert 50 <= r.candidate_index <= 400

    def test_terminal_dp_piecewise_linear_exact(self):
        y = np.concatenate(
            [np.linspace(10, 4, 200), np.linspace(4, 0.5, 150), ar1(650, 0.5, 11)]
        )
        r = detect_terminal_segment_dp(y, step=5)
        assert r.candidate_index == 350
        assert r.segmentation.breakpoints == [200, 350]
        assert r.diagnostics["transient_segments"] == 2

    def test_stationary_series_starts_at_zero_or_early(self):
        y = ar1(1200, 0.6, 12)
        assert detect_terminal_segment_dp(y, step=5).candidate_index == 0
        assert (
            detect_steady_state_suffix(
                y, objective="core4_acf", n_blocks=20
            ).candidate_index
            < 400
        )

    def test_fixed_width_global_min_is_late_biased_documented(self):
        # Documented limitation: with a fixed block width the sampling noise of
        # the diagnostics grows as the suffix shrinks, so global_min drifts late.
        y = ar1(1200, 0.6, 12)
        r = detect_steady_state_suffix(y, objective="mean", block_width=20)
        c, o = r.metadata["candidates"], r.metadata["objective_curve"]
        assert np.nanstd(o[c >= 1000]) > 3 * np.nanstd(o[c < 600])


# --------------------------------------------------------------------------- #
# D. AR(1) coefficient change
# --------------------------------------------------------------------------- #
class TestD_ARChange:
    def test_ar_cost_finds_phi_change(self):
        y = np.concatenate([ar1(400, 0.95, 1), ar1(400, 0.3, 2)])
        r = segment_dynamic_programming(y, "ar", order=1, n_segments=2)
        assert abs(r.breakpoints[0] - 400) <= 25
        d = ARCost(order=1).fit(y).diagnostics(0, 400)
        assert d["phi"][0] > 0.8 and set(d) >= {"intercept", "phi", "sigma2", "n_eff"}


# --------------------------------------------------------------------------- #
# E. outliers and robust alias
# --------------------------------------------------------------------------- #
class TestE_Outliers:
    def test_huber_more_robust_than_l2(self):
        y = two_level(seed=5)
        y[[50, 120, 200]] += 40.0  # gross outliers in the first regime
        h = segment_dynamic_programming(y, "huber", n_segments=2).breakpoints[0]
        assert abs(h - 300) <= 3

    def test_robust4_and_core3_huber_are_one_implementation(self):
        assert COMPOSITE_ALIASES["core3_huber"] == "robust4"
        assert resolve_objective("robust4") == resolve_objective("core3_huber")
        y = exp_transient()
        a = detect_steady_state_suffix(y, objective="robust4", n_blocks=20, step=5)
        b = detect_steady_state_suffix(y, objective="core3_huber", n_blocks=20, step=5)
        assert a.candidate_index == b.candidate_index
        np.testing.assert_allclose(
            a.metadata["objective_curve"], b.metadata["objective_curve"]
        )
        assert a.metadata["objective"] == b.metadata["objective"] == "robust4"

    def test_huber_helpers(self):
        r = np.array([-3.0, -0.5, 0.0, 0.5, 3.0])
        rho = huber_rho(r, 1.0)
        np.testing.assert_allclose(rho, [2.5, 0.125, 0.0, 0.125, 2.5])
        c = HuberCost().fit(np.concatenate([np.zeros(50), [100.0]]))
        assert abs(c.location(0, 51)) < 0.5  # median-like, not dragged by the outlier


# --------------------------------------------------------------------------- #
# F. no hidden floor / explicit bounds
# --------------------------------------------------------------------------- #
class TestF_NoFloor:
    def test_dp_finds_change_at_index_5(self):
        rng = np.random.default_rng(0)
        y = np.concatenate([np.full(5, 10.0), rng.normal(0, 0.1, 300)])
        assert segment_dynamic_programming(y, "l2", n_segments=2).breakpoints == [5]

    def test_suffix_first_candidate_is_zero(self):
        r = detect_steady_state_suffix(
            ar1(300, 0.3, 1), objective="core3", block_width=5
        )
        assert r.metadata["candidates"][0] == 0

    def test_mser_and_terminal_can_return_zero(self):
        y = ar1(400, 0.3, 2)
        assert mser(y).candidate_index == 0
        assert detect_terminal_segment_dp(y, step=4).candidate_index == 0

    def test_min_index_is_respected_everywhere(self):
        y = exp_transient(n=800)
        assert (
            segment_dynamic_programming(
                y, "l2", n_segments=2, min_index=500
            ).breakpoints[0]
            >= 500
        )
        assert (
            detect_steady_state_suffix(
                y, objective="core3", n_blocks=10, min_index=500
            ).candidate_index
            >= 500
        )
        assert (
            detect_steady_state_suffix(
                y, objective="core3", block_width=10, min_index=500
            ).metadata["candidates"][0]
            == 500
        )
        assert mser(y, min_index=300).candidate_index >= 300
        assert (
            detect_terminal_segment_dp(y, step=5, min_index=300).candidate_index >= 300
        )

    def test_negative_min_index_rejected(self):
        with pytest.raises(ValueError):
            detect_steady_state_suffix(
                ar1(100, 0.2, 0), objective="core3", block_width=5, min_index=-1
            )
        with pytest.raises(ValueError):
            mser(ar1(100, 0.2, 0), min_index=-1)


# --------------------------------------------------------------------------- #
# G. penalties
# --------------------------------------------------------------------------- #
class TestG_Penalties:
    def test_formulas(self):
        n = 1000
        assert penalty_value("none", 3, n, 2) == 0.0
        assert penalty_value("bic", 3, n, 2) == pytest.approx(3 * 2 * math.log(n))
        assert penalty_value("bic_effective", 3, n, 2, n_eff=100.0) == pytest.approx(
            3 * 2 * math.log(100.0)
        )
        assert penalty_value("mdl", 3, n, 2) == pytest.approx(
            3 * 2 * math.log(n) + 2 * math.log(n)
        )
        assert penalty_value(
            "bic", 3, n, 2, cost_scale="sse", noise_variance=4.0
        ) == pytest.approx(4.0 * 6 * math.log(n))

    def test_bic_effective_requires_n_eff(self):
        with pytest.raises(ValueError):
            penalty_value("bic_effective", 2, 100, 1)
        with pytest.raises(ValueError):
            penalty_value("nope", 2, 100, 1)

    def test_bic_effective_uses_tau(self):
        y = np.concatenate([ar1(400, 0.9, 1), ar1(400, 0.9, 2, mu=6.0)])
        info = estimate_autocorrelation(y)
        r = segment_dynamic_programming(
            y, "gaussian", max_segments=4, penalty="bic_effective", tau_info=info
        )
        assert r.metadata["n_eff"] == pytest.approx(info.ess)
        assert r.penalty_value > 0
        assert r.metadata["n_eff"] < y.size

    def test_sse_penalty_scaled_by_noise_variance(self):
        y = two_level(seed=2) * 3.0
        r = segment_dynamic_programming(y, "l2", n_segments=2, penalty="bic")
        assert r.metadata["noise_variance_for_penalty"] == pytest.approx(
            robust_noise_variance(y)
        )
        assert r.penalty_value == pytest.approx(
            2 * 1 * math.log(600) * r.metadata["noise_variance_for_penalty"]
        )


# --------------------------------------------------------------------------- #
# H. autocorrelation / blocking
# --------------------------------------------------------------------------- #
class TestH_Blocking:
    def test_block_breakpoints_map_back(self):
        t = np.arange(600) * 0.5
        r = segment_dynamic_programming(
            two_level(), "l2", n_segments=2, block_width=10, time=t
        )
        assert r.breakpoints == [300]
        assert r.metadata["breakpoints_block_space"] == [30]
        assert r.breakpoint_times == [150.0]
        assert r.metadata["block_width"] == 10

    def test_auto_block_width_uses_tau(self):
        y = np.concatenate([ar1(400, 0.8, 1), ar1(400, 0.8, 2, mu=8.0)])
        r = segment_dynamic_programming(y, "l2", n_segments=2, block_width="auto")
        assert r.metadata["block_width"] == max(1, round(r.metadata["tau_int"]))
        assert r.breakpoints[0] % r.metadata["block_width"] == 0

    def test_double_correction_raises(self):
        with pytest.raises(ValueError, match="bic_effective"):
            segment_dynamic_programming(
                two_level(), "l2", block_width=5, penalty="bic_effective"
            )

    def test_ar_with_blocking_warns(self):
        with pytest.warns(UserWarning):
            segment_dynamic_programming(
                np.concatenate([ar1(300, 0.9, 1), ar1(300, 0.2, 2)]),
                "ar",
                n_segments=2,
                block_width=5,
            )

    def test_estimate_autocorrelation_edge_cases(self):
        assert not estimate_autocorrelation(np.array([1.0, 2.0])).valid
        assert not estimate_autocorrelation(np.ones(50)).valid
        assert not estimate_autocorrelation(np.array([1.0, np.nan, 2.0, 3.0])).valid
        info = estimate_autocorrelation(ar1(2000, 0.5, 4))
        assert info.valid and 1.0 < info.tau_int < 6.0 and info.ess < info.n

    def test_resolve_block_width(self):
        y = ar1(500, 0.5, 4)
        assert resolve_block_width(y, None)[0] == 1
        assert resolve_block_width(y, 7)[0] == 7
        assert resolve_block_width(y, "auto")[0] >= 1
        with pytest.raises(ValueError):
            resolve_block_width(y, 0)
        with pytest.raises(ValueError):
            resolve_block_width(y, 10_000)
        with pytest.raises(ValueError):
            resolve_block_width(np.ones(50), "auto")
        with pytest.raises(ValueError):
            resolve_block_width(y, "bogus")


# --------------------------------------------------------------------------- #
# I. validation
# --------------------------------------------------------------------------- #
class TestI_Validation:
    def test_no_checks_means_no_verdict(self):
        v = validate_steady_state(exp_transient(), 300)
        assert v.accepted is None and v.failed_checks == []
        assert {
            "slope",
            "cusum",
            "mean",
            "variance",
            "acf",
            "huber",
            "ess",
            "tau_int",
            "n_samples",
        } <= set(v.diagnostics)

    def test_gates_and_directions(self):
        y = exp_transient()
        v = validate_steady_state(y, 0, checks={"slope": 0.5, "cusum": 2.0})
        assert v.accepted is False and set(v.failed_checks) == {"slope", "cusum"}
        v = validate_steady_state(
            y, 300, checks={"min_samples": 100, "min_ess": 30, "slope": 1.0}
        )
        assert v.accepted is True
        v = validate_steady_state(y, 300, checks={"min_samples": 10_000})
        assert v.failed_checks == ["min_samples"]

    def test_adf_kpss_run_only_when_asked(self):
        y = ar1(500, 0.3, 9)
        v = validate_steady_state(y, 0)
        assert "adf_pvalue" not in v.diagnostics
        v = validate_steady_state(
            y, 0, checks={"adf_pvalue": 0.05, "kpss_pvalue": 0.01}
        )
        assert v.accepted is True
        v = validate_steady_state(y, 0, run_adf=True, run_kpss=True)
        assert (
            0 <= v.diagnostics["adf_pvalue"] <= 1
            and 0 <= v.diagnostics["kpss_pvalue"] <= 1
        )

    def test_invalid_inputs(self):
        y = ar1(100, 0.3, 9)
        with pytest.raises(ValueError):
            validate_steady_state(y, 0, checks={"bogus": 1.0})
        with pytest.raises(ValueError):
            validate_steady_state(y, 0, checks={"slope": float("nan")})
        with pytest.raises(IndexError):
            validate_steady_state(y, 100)

    def test_nan_diagnostic_fails_its_gate(self):
        y = ar1(100, 0.3, 9)
        v = validate_steady_state(y, 0, checks={"acf": 1.0}, block_width=3, acf_lags=10)
        assert math.isnan(v.diagnostics["acf"]) and v.failed_checks == ["acf"]

    def test_nonfinite_suffix(self):
        y = ar1(100, 0.3, 9)
        y[50] = np.nan
        v = validate_steady_state(y, 10, checks={"slope": 1.0})
        assert v.accepted is False
        assert validate_steady_state(y, 10).accepted is None

    def test_block_width_none_skips_block_diagnostics(self):
        v = validate_steady_state(ar1(100, 0.3, 9), 0, block_width=None)
        assert v.diagnostics["block_width"] is None and math.isnan(
            v.diagnostics["mean"]
        )


# --------------------------------------------------------------------------- #
# J. selection rules
# --------------------------------------------------------------------------- #
class TestJ_Selection:
    S = np.array([5.0, 4.0, 3.05, 3.0, 3.02, 3.01, 3.0, 3.5])

    def test_rules(self):
        assert select_candidate(self.S)[0] == 3
        assert (
            select_candidate(self.S, selection="earliest_near_optimal", tolerance=0.06)[
                0
            ]
            == 2
        )
        assert (
            select_candidate(
                self.S, selection="earliest_persistent", tolerance=0.06, persistence=3
            )[0]
            == 2
        )
        pos, info = select_candidate(
            self.S, selection="earliest_persistent", tolerance=0.001, persistence=3
        )
        assert pos == 3 and "note" in info  # no persistent run: falls back and says so

    def test_parameters_are_required(self):
        with pytest.raises(ValueError):
            select_candidate(self.S, selection="earliest_near_optimal")
        with pytest.raises(ValueError):
            select_candidate(self.S, selection="earliest_persistent", tolerance=0.1)
        with pytest.raises(ValueError):
            select_candidate(self.S, selection="bogus")

    def test_all_nan(self):
        assert select_candidate(np.full(4, np.nan))[0] is None

    def test_rules_through_detector(self):
        y = exp_transient()
        base = detect_steady_state_suffix(y, objective="core3", n_blocks=20, step=5)
        near = detect_steady_state_suffix(
            y,
            objective="core3",
            n_blocks=20,
            step=5,
            selection="earliest_near_optimal",
            tolerance=0.05,
        )
        pers = detect_steady_state_suffix(
            y,
            objective="core3",
            n_blocks=20,
            step=5,
            selection="earliest_persistent",
            tolerance=0.05,
            persistence=3,
        )
        assert near.candidate_index <= base.candidate_index
        assert pers.candidate_index <= base.candidate_index
        assert near.metadata["selection"]["rule"] == "earliest_near_optimal"


# --------------------------------------------------------------------------- #
# K. result types and serialization
# --------------------------------------------------------------------------- #
class TestK_Results:
    def _res(self):
        return detect_steady_state(
            exp_transient(),
            method="suffix",
            n_blocks=20,
            step=10,
            checks={"slope": 1.0},
            time=np.arange(1200) * 0.5,
        )

    def test_status_validation(self):
        with pytest.raises(ValueError):
            SteadyStateResult(
                status="weird",
                method="x",
                candidate_index=None,
                candidate_time=None,
                start_index=None,
                start_time=None,
                accepted=None,
                objective_value=None,
                n=10,
            )

    def test_derived_counts(self):
        r = self._res()
        assert r.n_discarded == r.start_index and r.n_retained == r.n - r.start_index
        assert r.retained_fraction == pytest.approx(r.n_retained / r.n)
        assert r.candidate_time == pytest.approx(r.candidate_index * 0.5)

    def test_to_record_and_records(self):
        r = self._res()
        rec = r.to_record(member="m0")
        assert rec["member"] == "m0" and rec["status"] == r.status
        assert rec["accepted"] is True and "validation_failed_checks" in rec
        recs = results_to_records({"a": r, "b": r})
        assert len(recs) == 2 and recs[0]["member"] == "a"
        df = results_to_dataframe({"a": r, "b": r})
        assert list(df["member"]) == ["a", "b"]
        assert len(results_to_dataframe([r, r])) == 2

    def test_json_round_trip(self, tmp_path):
        r = self._res()
        d = result_to_dict(r)
        assert "objective_curve" not in d["metadata"]
        text = result_to_json(r, str(tmp_path / "r.json"))
        back = json.loads(text)
        assert (
            back["candidate_index"] == r.candidate_index
            and back["validation"]["accepted"] is True
        )
        assert os.path.exists(tmp_path / "r.json")
        full = result_to_dict(r, include_curves=True)
        assert len(full["metadata"]["objective_curve"]) == len(r.metadata["candidates"])
        json.dumps(full)  # nothing non-serialisable left

    def test_segmentation_result_serialises(self):
        seg = segment_dynamic_programming(
            two_level(), "gaussian", max_segments=3, penalty="bic"
        )
        d = result_to_dict(seg)
        assert d["breakpoints"] == seg.breakpoints and "k_search" not in d["metadata"]
        assert isinstance(json.dumps(result_to_dict(seg, include_curves=True)), str)


# --------------------------------------------------------------------------- #
# L. DataStream / Ensemble / trim / CLI integration
# --------------------------------------------------------------------------- #
@pytest.fixture
def stream():
    t = np.arange(1200) * 0.5
    return DataStream(pd.DataFrame({"time": t, "Q": exp_transient()}))


class TestL_Integration:
    def test_factory_registers_dp_and_keeps_existing(self):
        assert isinstance(build_trim_strategy("dp"), DynamicProgrammingTrimStrategy)
        assert isinstance(
            build_trim_strategy("dynamic_programming"), DynamicProgrammingTrimStrategy
        )
        assert isinstance(build_trim_strategy("std"), QuantileTrimStrategy)
        with pytest.raises(ValueError, match="dynamic_programming"):
            build_trim_strategy("nope")

    def test_trim_dp_and_alias_equivalent(self, stream):
        a = stream.trim(
            "Q", method="dp", detector="suffix", detector_kwargs={"n_blocks": 20}
        )
        b = stream.trim(
            "Q",
            method="dynamic_programming",
            detector="suffix",
            detector_kwargs={"n_blocks": 20},
        )
        assert len(a.data) > 0 and a.data.equals(b.data)
        md = a.trim_metadata
        assert (
            md["method"] == "dynamic_programming:suffix"
            and md["status"] == STATUS_CANDIDATE_ONLY
        )
        assert md["sss_start"] == pytest.approx(md["candidate_index"] * 0.5)
        assert isinstance(md["steady_state_result"], SteadyStateResult)
        assert a.data["time"].iloc[0] == pytest.approx(md["sss_start"])
        assert (
            a.history[-1]["operation"].lower().startswith("trim")
            or "trim" in a.history[-1]["operation"].lower()
        )
        assert a.history[-1]["options"]["status"] == STATUS_CANDIDATE_ONLY

    def test_trim_other_detectors(self, stream):
        assert len(stream.trim("Q", method="dp", detector="mser").data) > 0
        assert (
            len(
                stream.trim(
                    "Q",
                    method="dp",
                    detector="terminal_dp",
                    detector_kwargs={"step": 5},
                ).data
            )
            > 0
        )
        assert (
            len(
                stream.trim(
                    "Q",
                    method="dp",
                    detector="dp",
                    detector_kwargs={"cost": "linear", "n_segments": 3},
                ).data
            )
            > 0
        )

    def test_trim_rejected_gives_empty_with_reason(self, stream):
        out = stream.trim(
            "Q",
            method="dp",
            detector="suffix",
            detector_kwargs={"n_blocks": 20},
            checks={"cusum": 1e-9},
        )
        assert len(out.data) == 0
        assert (
            "failed_checks" in out.trim_metadata["message"]
            and out.trim_metadata["status"] == STATUS_REJECTED
        )

    def test_no_leading_drop_and_no_adf_precheck_by_default(self):
        t = np.arange(600) * 1.0
        y = ar1(600, 0.3, 4) - 50.0  # entirely negative signal
        ds = DataStream(pd.DataFrame({"time": t, "Q": y}))
        out = ds.trim("Q", method="dp", detector="mser")
        assert len(out.data) == len(ds.data) - out.trim_metadata["candidate_index"]
        strat = DynamicProgrammingTrimStrategy(
            detector="mser", drop_leading_nonpositive=True
        )
        y2 = np.concatenate([np.zeros(20), np.abs(ar1(580, 0.3, 4)) + 1])
        ds2 = DataStream(pd.DataFrame({"time": np.arange(600.0), "Q": y2}))
        out2 = TrimDataStreamOperation(strategy=strat)(ds2, column_name="Q")
        assert out2.data["time"].iloc[0] >= 20

    def test_require_stationary_opt_in(self, stream):
        walk = DataStream(
            pd.DataFrame(
                {
                    "time": np.arange(600.0),
                    "Q": np.cumsum(np.random.default_rng(3).normal(size=600)),
                }
            )
        )
        strat = DynamicProgrammingTrimStrategy(detector="mser", require_stationary=True)
        out = TrimDataStreamOperation(strategy=strat)(walk, column_name="Q")
        assert len(out.data) == 0 and "stationary" in out.trim_metadata["message"]
        # without the opt-in pre-check the detector still runs on the same input
        out2 = TrimDataStreamOperation(
            strategy=DynamicProgrammingTrimStrategy(detector="mser")
        )(walk, column_name="Q")
        assert len(out2.data) > 0
        # and a stationary record passes the pre-check
        out3 = TrimDataStreamOperation(strategy=strat)(stream, column_name="Q")
        assert len(out3.data) > 0

    def test_start_time_explicit_floor(self, stream):
        strat = DynamicProgrammingTrimStrategy(detector="mser", start_time=200.0)
        out = TrimDataStreamOperation(strategy=strat)(stream, column_name="Q")
        assert out.data["time"].iloc[0] >= 200.0

    def test_strategy_rejects_unknown_detector_and_missing_time(self):
        with pytest.raises(ValueError):
            DynamicProgrammingTrimStrategy(detector="bogus")
        strat = DynamicProgrammingTrimStrategy(detector="mser")
        ds = DataStream(pd.DataFrame({"Q": ar1(50, 0.2, 1)}))  # index becomes time
        assert (
            len(TrimDataStreamOperation(strategy=strat)(ds, column_name="Q").data) > 0
        )
        assert strat.method_name == "dynamic_programming"

    def test_datastream_detect_steady_state(self, stream):
        r = stream.detect_steady_state("Q", method="suffix", n_blocks=20)
        assert isinstance(r, SteadyStateResult) and r.candidate_time == pytest.approx(
            r.candidate_index * 0.5
        )
        assert len(stream.data) == 1200  # not modified
        r2 = stream.detect_steady_state(method="mser")  # auto column
        assert r2.method == "mser"
        with pytest.raises(KeyError):
            stream.detect_steady_state("nope")
        two = DataStream(
            pd.DataFrame(
                {"time": np.arange(10.0), "a": np.arange(10.0), "b": np.arange(10.0)}
            )
        )
        with pytest.raises(ValueError):
            two.detect_steady_state()

    def test_ensemble_detect_steady_state(self):
        members = [
            DataStream(
                pd.DataFrame(
                    {"time": np.arange(1200) * 0.5, "Q": exp_transient(seed=s)}
                )
            )
            for s in (100, 101)
        ]
        res = Ensemble(members).detect_steady_state(
            "Q", method="suffix", n_blocks=20, step=5
        )
        assert list(res) == ["member_0000", "member_0001"]
        assert all(isinstance(v, SteadyStateResult) for v in res.values())
        assert results_to_dataframe(res).shape[0] == 2

    def test_cli_steady_state(self, tmp_path, capsys):
        from quends.cli import main

        csv = tmp_path / "s.csv"
        pd.DataFrame({"time": np.arange(1200) * 0.5, "Q": exp_transient()}).to_csv(
            csv, index=False
        )
        js = tmp_path / "out.json"
        assert (
            main(
                [
                    "steady-state",
                    str(csv),
                    "Q",
                    "--method",
                    "suffix",
                    "--n-blocks",
                    "20",
                    "--step",
                    "5",
                    "--check",
                    "slope=1.0",
                    "--json",
                    str(js),
                ]
            )
            == 0
        )
        out = capsys.readouterr().out
        assert (
            "status         : accepted" in out
            and json.load(open(js))["method"] == "suffix"
        )
        assert main(["steady-state", str(csv), "Q", "--method", "mser"]) == 0
        assert (
            main(
                [
                    "steady-state",
                    str(csv),
                    "Q",
                    "--method",
                    "dp",
                    "--cost",
                    "linear",
                    "--step",
                    "5",
                ]
            )
            == 0
        )
        assert (
            main(
                [
                    "steady-state",
                    str(csv),
                    "Q",
                    "--method",
                    "terminal_dp",
                    "--step",
                    "5",
                    "--min-index",
                    "50",
                ]
            )
            == 0
        )
        assert (
            main(["steady-state", str(csv), "Q", "--block-width", "20", "--step", "5"])
            == 0
        )
        with pytest.raises(SystemExit):
            main(["steady-state", str(csv), "Q", "--check", "slope"])
        assert main([]) == 0

    def test_package_exports(self):
        assert quends.steady_state.detect_steady_state is detect_steady_state
        assert "DynamicProgrammingTrimStrategy" in dir(quends)


# --------------------------------------------------------------------------- #
# cost interface
# --------------------------------------------------------------------------- #
class TestCosts:
    def test_l2_matches_direct_and_batch(self):
        y = np.random.default_rng(0).normal(size=500)
        c = L2Cost().fit(y)
        direct = float(np.sum((y[37:412] - y[37:412].mean()) ** 2))
        assert c.cost(37, 412) == pytest.approx(direct)
        np.testing.assert_allclose(
            c.cost_batch(np.array([0, 37, 100]), 412),
            [c.cost(0, 412), c.cost(37, 412), c.cost(100, 412)],
        )
        assert c.noise_variance() == pytest.approx(robust_noise_variance(y))
        assert c.n == 500

    @pytest.mark.parametrize(
        "name,kw",
        [
            ("l2", {}),
            ("gaussian", {}),
            ("linear", {}),
            ("poly", {"degree": 2}),
            ("huber", {}),
            ("ar", {"order": 2}),
            ("l2", {"loglik": True}),
            ("huber", {"loglik": True}),
            ("linear", {"loglik": True}),
        ],
    )
    def test_batch_equals_scalar_for_every_cost(self, name, kw):
        y = np.cumsum(np.random.default_rng(1).normal(size=300)) * 0.1 + np.linspace(
            0, 3, 300
        )
        c = build_segment_cost(name, **kw).fit(y, np.arange(300.0))
        starts = np.array([0, 10, 100, 250])
        np.testing.assert_allclose(
            c.cost_batch(starts, 300),
            [c.cost(int(s), 300) for s in starts],
            rtol=1e-9,
            atol=1e-9,
        )
        assert (
            c.name
            and c.cost_scale in ("sse", "neg2loglik")
            and isinstance(c.parameters, dict)
        )

    def test_trend_costs(self):
        t = np.arange(200.0)
        lc = LinearTrendCost().fit(3 + 0.5 * t, t)
        assert lc.cost(0, 200) == pytest.approx(0.0, abs=1e-8)
        d = lc.diagnostics(0, 200)
        assert d["rss"] == pytest.approx(0.0, abs=1e-8) and "slope" in d
        pc = PolynomialTrendCost(2).fit(1 + t + 0.01 * t**2, t)
        assert pc.cost(0, 200) == pytest.approx(0.0, abs=1e-5)
        with pytest.raises(ValueError):
            PolynomialTrendCost(0)
        with pytest.raises(ValueError):
            PolynomialTrendCost(4)
        assert LinearTrendCost().name == "linear"

    def test_min_size_bounds_and_fit_state(self):
        c = GaussianCost().fit(np.arange(10.0))
        assert c.cost(3, 4) == math.inf  # below min_size 2
        with pytest.raises(IndexError):
            c.cost(-1, 5)
        with pytest.raises(IndexError):
            c.cost(5, 11)
        with pytest.raises(IndexError):
            c.cost(6, 5)
        with pytest.raises(ValueError, match="fit"):
            L2Cost().cost(0, 1)
        with pytest.raises(ValueError):
            L2Cost().fit(np.array([1.0, np.nan]))
        with pytest.raises(ValueError):
            L2Cost().fit(np.ones((2, 2)))

    def test_ar_cost(self):
        y = ar1(300, 0.7, 5)
        c = ARCost(order=1).fit(y)
        assert c.min_size == 6 and c.n_params == 3
        assert c.cost(0, 3) == math.inf
        with pytest.raises(ValueError):
            ARCost(order=0)
        with pytest.warns(UserWarning):
            ARCost(order=3).fit(np.arange(5.0))

    def test_registry_and_kernel(self):
        assert {
            "l2",
            "gaussian",
            "linear",
            "poly",
            "polynomial",
            "huber",
            "ar",
            "kernel",
        } <= set(COST_REGISTRY)
        with pytest.raises(NotImplementedError):
            KernelCost()
        with pytest.raises(ValueError):
            build_segment_cost("bogus")
        c = L2Cost()
        assert build_segment_cost(c) is c
        with pytest.raises(TypeError):
            build_segment_cost(42)

    def test_robust_noise_variance(self):
        assert robust_noise_variance(np.ones(10)) > 0
        assert robust_noise_variance(np.array([1.0])) > 0


# --------------------------------------------------------------------------- #
# DP engine edge cases
# --------------------------------------------------------------------------- #
class TestDPEngine:
    def test_impossible_k(self):
        r = segment_dynamic_programming(
            np.random.default_rng(0).normal(size=100),
            "l2",
            n_segments=4,
            min_segment_size=50,
        )
        assert r.status == STATUS_NO_ADMISSIBLE and r.breakpoints == []

    def test_single_segment(self):
        r = segment_dynamic_programming(
            np.random.default_rng(0).normal(size=100), "gaussian", n_segments=1
        )
        assert r.n_segments == 1 and r.breakpoints == [] and r.status == "ok"

    def test_candidate_grid_options(self):
        y = two_level()
        r = segment_dynamic_programming(y, "l2", n_segments=2, step=10)
        assert r.breakpoints == [300]
        r = segment_dynamic_programming(
            y, "l2", n_segments=2, candidate_indices=[100, 300, 500]
        )
        assert r.breakpoints == [300]
        with pytest.raises(ValueError):
            segment_dynamic_programming(
                y, "l2", n_segments=2, candidate_indices=[100], step=2
            )

    def test_input_validation(self):
        with pytest.raises(ValueError):
            segment_dynamic_programming(np.array([1.0, np.nan]), "l2")
        with pytest.raises(ValueError):
            segment_dynamic_programming(two_level(), "l2", time=np.arange(10.0))
        with pytest.raises(ValueError):
            segment_dynamic_programming(two_level(), "l2", penalty="bogus")
        with pytest.raises(ValueError):
            segment_dynamic_programming(two_level(), "l2", n_segments=0)
        with pytest.raises(ValueError):
            segment_dynamic_programming(two_level(), "l2", max_segments=0)

    def test_cost_instance_and_kwargs(self):
        c = GaussianCost(variance_floor=1e-6)
        r = segment_dynamic_programming(two_level(), c, n_segments=2)
        assert r.cost_name == "gaussian" and r.breakpoints == [300]
        r = segment_dynamic_programming(two_level(), "poly", degree=1, n_segments=2)
        assert abs(r.breakpoints[0] - 300) <= 5


# --------------------------------------------------------------------------- #
# suffix locator specifics
# --------------------------------------------------------------------------- #
class TestSuffixLocator:
    def test_presets_cover_spec(self):
        for name in (
            "core3",
            "core4_acf",
            "robust4",
            "core4_huber",
            "drift",
            "extended",
            "variance_acf",
            "mean_acf",
            "mean_variance_acf",
            "slope_variance_acf",
        ):
            assert name in COMPOSITE_PRESETS
        assert resolve_objective("core4")[0] == "core4_acf"

    def test_custom_weights_and_errors(self):
        y = exp_transient(n=600)
        r = detect_steady_state_suffix(
            y, objective={"slope": 0.7, "cusum": 0.3}, n_blocks=10, step=5
        )
        assert r.metadata["objective"] == "custom" and set(r.metadata["weights"]) == {
            "slope",
            "cusum",
        }
        for bad in ({}, {"bogus": 1.0}, {"slope": -1.0}, {"slope": 0.0}):
            with pytest.raises(ValueError):
                resolve_objective(bad)
        with pytest.raises(TypeError):
            resolve_objective(3)
        with pytest.raises(ValueError):
            resolve_objective("nonsense")

    def test_normalisation(self):
        v = np.array([0.0, 1.0, 2.0, 3.0, np.nan, 100.0])
        out = suffix_mod.normalize_scores(v, "robust_05_95")
        assert out[0] == 0.0 and out[-1] == 1.0 and math.isnan(out[4])
        assert suffix_mod.normalize_scores(v, "none") is v or np.array_equal(
            suffix_mod.normalize_scores(v, "none"), v, equal_nan=True
        )
        assert np.all(
            np.isnan(suffix_mod.normalize_scores(np.full(3, np.nan), "robust_05_95"))
        )
        with pytest.raises(ValueError):
            suffix_mod.normalize_scores(v, "bogus")
        r = detect_steady_state_suffix(
            exp_transient(n=600),
            objective="core3",
            n_blocks=10,
            normalize="robust_05_95",
            step=5,
        )
        assert 0.0 <= r.objective_value <= 1.0 and "mean_normalized" in r.diagnostics

    def test_structural_limits_and_errors(self):
        y = ar1(300, 0.3, 1)
        assert (
            detect_steady_state_suffix(
                np.array([1.0, 2.0, 3.0]), objective="core3", block_width=2
            ).status
            == STATUS_INSUFFICIENT_DATA
        )
        with pytest.raises(ValueError):
            detect_steady_state_suffix(y, objective="core3", block_width=None)
        with pytest.raises(ValueError):
            detect_steady_state_suffix(y, objective="core3", n_blocks=1)
        with pytest.raises(ValueError):
            detect_steady_state_suffix(
                y, objective="core4_acf", block_width=5, acf_lags=10
            )
        with pytest.raises(ValueError):
            detect_steady_state_suffix(
                y, objective="core3", block_width=5, candidate_indices=[1], step=2
            )
        with pytest.raises(ValueError):
            detect_steady_state_suffix(
                y, objective="core3", block_width=5, candidate_indices=[100_000]
            )
        with pytest.raises(ValueError):
            detect_steady_state_suffix(
                y, objective="core3", block_width=5, min_suffix_size=1
            )
        with pytest.raises(ValueError):
            detect_steady_state_suffix(
                np.array([1.0, np.nan]), objective="core3", block_width=1
            )
        with pytest.raises(ValueError):
            detect_steady_state_suffix(
                y, objective="core3", block_width=5, time=np.arange(3.0)
            )
        bad = AutocorrelationInfo(
            tau_int=math.nan,
            ess=math.nan,
            n=300,
            max_lag=0,
            method="x",
            valid=False,
            reason="r",
        )
        with pytest.raises(ValueError):
            detect_steady_state_suffix(
                y, objective="core3", block_width="auto", tau_info=bad
            )
        good = estimate_autocorrelation(y)
        r = detect_steady_state_suffix(
            y, objective="core3", block_width="auto", tau_info=good
        )
        assert r.metadata["block_width"] == max(1, round(good.tau_int))
        r = detect_steady_state_suffix(
            y, objective="core3", block_width=5, candidate_indices=[0, 50, 100]
        )
        assert list(r.metadata["candidates"]) == [0, 50, 100]

    def test_n_blocks_acf_min_suffix(self):
        y = ar1(600, 0.3, 1)
        r = detect_steady_state_suffix(
            y, objective="core4_acf", n_blocks=10, acf_lags=5
        )
        assert r.metadata["min_suffix_size"] == 10 * 7
        assert np.all(np.isfinite(r.metadata["objective_curve"]))
        assert r.metadata["block_widths"].min() >= 7

    def test_diagnostics_small_inputs(self):
        d = compute_suffix_diagnostics(np.arange(3.0), block_width=2, acf_lags=1)
        assert (
            math.isnan(d["mean"]) and math.isnan(d["acf"]) and math.isfinite(d["slope"])
        )
        assert math.isnan(suffix_mod.block_variance_stability(np.arange(10.0), 1))
        assert math.isnan(suffix_mod.cusum_stability(np.array([1.0])))
        assert math.isnan(suffix_mod.huber_suffix(np.array([1.0])))
        assert math.isnan(suffix_mod.slope_stability(np.array([1.0, 2.0])))
        with pytest.raises(ValueError):
            compute_suffix_diagnostics(np.arange(10.0), block_width=2, which=["bogus"])
        with pytest.raises(ValueError):
            suffix_mod.acf_stability(np.arange(50.0), 10, 0)
        assert (
            suffix_mod.huber_suffix(np.array([1.0, 1.0, 1.0, 5.0])) >= 0
        )  # zero MAD fallback
        assert math.isfinite(suffix_mod.cusum_stability(np.ones(10)))

    def test_all_inadmissible_gives_insufficient(self):
        r = detect_steady_state_suffix(
            np.ones(40), objective="core4_acf", block_width=4, acf_lags=1
        )
        assert r.status in (STATUS_INSUFFICIENT_DATA, STATUS_CANDIDATE_ONLY)


# --------------------------------------------------------------------------- #
# MSER specifics
# --------------------------------------------------------------------------- #
class TestMSER:
    def test_curve_matches_definition(self):
        y = np.random.default_rng(2).normal(size=50)
        c = mser_curve(y)
        for d in (0, 7, 25):
            tail = y[d:]
            assert c[d] == pytest.approx(
                np.sum((tail - tail.mean()) ** 2) / (50 - d) ** 2
            )
        assert c.size == 26
        assert mser_curve(np.array([1.0])).size == 0
        with pytest.raises(ValueError):
            mser_curve(y, max_fraction=0.0)

    def test_batching_and_auto(self):
        rng = np.random.default_rng(0)
        y = np.concatenate([np.linspace(8, 0, 150), rng.normal(0, 1, 850)])
        r = mser(y, batch_size=5)
        assert r.candidate_index == r.metadata["d_batch"] * 5
        assert mser(y, batch_size="auto").metadata["batch_size"] >= 1
        assert (
            mser(y, batch_size="auto", tau_info=estimate_autocorrelation(y)).method
            == "mser"
        )
        bad = AutocorrelationInfo(math.nan, math.nan, 10, 0, "x", False, "r")
        with pytest.raises(ValueError):
            mser(y, batch_size="auto", tau_info=bad)
        with pytest.raises(ValueError):
            mser(np.array([1.0, np.nan]))
        with pytest.raises(ValueError):
            mser(y, time=np.arange(3.0))

    def test_insufficient(self):
        assert mser(np.array([1.0])).status == STATUS_INSUFFICIENT_DATA
        assert mser(ar1(100, 0.2, 1), min_index=90).status == STATUS_INSUFFICIENT_DATA


# --------------------------------------------------------------------------- #
# terminal DP specifics
# --------------------------------------------------------------------------- #
class TestTerminalDP:
    Y = np.concatenate(
        [np.linspace(10, 4, 200), np.linspace(4, 0.5, 150), ar1(650, 0.5, 11)]
    )

    def test_scale_conversion_recorded_and_gaussian_needs_none(self):
        r = detect_terminal_segment_dp(self.Y, step=5)
        assert r.metadata["scale_conversion"] == {
            "transient": "rebuilt with loglik=True"
        }
        g = detect_terminal_segment_dp(
            self.Y, step=5, transient_cost="gaussian", terminal_cost="gaussian"
        )
        assert g.metadata["scale_conversion"] == {}

        class _SseOnly(L2Cost):  # an SSE-scale cost with no likelihood form
            def __init__(self):
                super().__init__()

        with pytest.raises(ValueError, match="likelihood"):
            detect_terminal_segment_dp(self.Y, step=5, transient_cost=_SseOnly())

    def test_normalized_mixture(self):
        with pytest.raises(ValueError):
            detect_terminal_segment_dp(self.Y, mode="normalized_mixture")
        r = detect_terminal_segment_dp(
            self.Y, step=5, mode="normalized_mixture", lambda_=0.5
        )
        assert (
            r.metadata["mode"] == "normalized_mixture" and r.metadata["lambda"] == 0.5
        )
        assert math.isnan(r.segmentation.penalty_value)

    def test_penalties_and_errors(self):
        for pen in ("none", "bic", "mdl", "bic_effective"):
            r = detect_terminal_segment_dp(self.Y, step=5, penalty=pen)
            assert r.status == STATUS_CANDIDATE_ONLY
        with pytest.raises(ValueError):
            detect_terminal_segment_dp(self.Y, mode="bogus")
        with pytest.raises(ValueError):
            detect_terminal_segment_dp(self.Y, penalty="bogus")
        with pytest.raises(ValueError):
            detect_terminal_segment_dp(self.Y, max_transient_segments=0)
        with pytest.raises(ValueError):
            detect_terminal_segment_dp(self.Y, candidate_indices=[1], step=2)
        with pytest.raises(ValueError):
            detect_terminal_segment_dp(np.array([1.0, np.nan]))
        with pytest.raises(ValueError):
            detect_terminal_segment_dp(self.Y, time=np.arange(3.0))
        bad = AutocorrelationInfo(math.nan, math.nan, 10, 0, "x", False, "r")
        with pytest.raises(ValueError):
            detect_terminal_segment_dp(self.Y, penalty="bic_effective", tau_info=bad)

    def test_no_admissible(self):
        r = detect_terminal_segment_dp(
            np.arange(20.0), max_transient_segments=2, min_terminal_size=50
        )
        assert r.status == STATUS_NO_ADMISSIBLE and r.candidate_index is None

    def test_time_and_diagnostics(self):
        t = np.arange(self.Y.size) * 2.0
        r = detect_terminal_segment_dp(self.Y, time=t, step=5)
        assert r.candidate_time == 700.0 and r.segmentation.breakpoint_times == [
            400.0,
            700.0,
        ]
        assert (
            "terminal_fit" in r.diagnostics and "phi" in r.diagnostics["terminal_fit"]
        )


# --------------------------------------------------------------------------- #
# API dispatch
# --------------------------------------------------------------------------- #
class TestAPI:
    def test_dispatch_and_aliases(self):
        y = exp_transient(n=800)
        assert (
            detect_steady_state(
                y, method="segmentation", cost="linear", n_segments=2
            ).method
            == "dp"
        )
        assert detect_steady_state(y, method="terminal", step=5).method == "terminal_dp"
        with pytest.raises(ValueError):
            detect_steady_state(y, method="bogus")
        r = detect_steady_state(
            np.random.default_rng(0).normal(size=100),
            method="dp",
            n_segments=4,
            min_segment_size=50,
        )
        assert r.status == STATUS_NO_ADMISSIBLE and r.candidate_index is None
        assert (
            detect_steady_state(
                np.arange(50.0), method="mser", checks={"slope": 1.0}
            ).validation
            is not None
        )

    def test_validation_only_kwargs_keeps_candidate_status(self):
        r = detect_steady_state(
            exp_transient(n=600), method="mser", validation_kwargs={"run_adf": True}
        )
        assert (
            r.status == STATUS_CANDIDATE_ONLY
            and r.accepted is None
            and "adf_pvalue" in r.validation.diagnostics
        )

    def test_locate_and_validate(self):
        y = exp_transient()
        ok = locate_and_validate(
            y, method="suffix", n_blocks=20, step=5, checks={"slope": 1.0}
        )
        assert ok.status == STATUS_ACCEPTED
        r = locate_and_validate(
            y,
            method="suffix",
            n_blocks=20,
            step=5,
            checks={"cusum": 1e-9},
            search_next=True,
            max_candidates=3,
        )
        assert r.status == STATUS_REJECTED and len(r.metadata["validation_trials"]) == 3
        idx = [d["candidate_index"] for d in r.metadata["validation_trials"]]
        assert len(set(idx)) == 3  # distinct local minima, not adjacent suffixes
        assert (
            min(abs(a - b) for a in idx for b in idx if a != b) >= 5
        )  # at least one candidate step apart
        r = locate_and_validate(
            y,
            method="suffix",
            n_blocks=20,
            step=5,
            checks={"cusum": 2.5},
            search_next=True,
            max_candidates=6,
        )
        assert r.status in (STATUS_ACCEPTED, STATUS_REJECTED)
        if "validation_trials" in r.metadata and r.status == STATUS_ACCEPTED:
            assert r.metadata["validation_trials"][-1]["accepted"] is True
        m = locate_and_validate(
            y, method="mser", checks={"cusum": 1e-9}, search_next=True
        )
        assert "not applicable" in m.metadata["search_next"]
        no = locate_and_validate(y, method="mser")
        assert no.status == STATUS_CANDIDATE_ONLY

    def test_local_minima_helper(self):
        from quends.steady_state.api import _local_minima

        assert list(_local_minima(np.array([3.0, 1.0, 2.0, np.nan, 0.5, 0.7]))) == [
            1,
            4,
        ]
        assert _local_minima(np.array([])).size == 0


# --------------------------------------------------------------------------- #
# edge cases / error paths
# --------------------------------------------------------------------------- #
class TestEdgeCases:
    def test_dp_input_validation(self):
        y = two_level()
        with pytest.raises(ValueError):
            segment_dynamic_programming(y, "l2", n_segments=2, step=0)
        with pytest.raises(ValueError):
            segment_dynamic_programming(y, "l2", n_segments=2, min_index=10_000)
        with pytest.raises(ValueError):
            segment_dynamic_programming(y, "l2", n_segments=2, min_index=-1)
        with pytest.raises(ValueError):
            segment_dynamic_programming(
                y, "l2", n_segments=2, candidate_indices=[-5, 10]
            )
        with pytest.raises(ValueError):
            segment_dynamic_programming(np.ones((3, 3)), "l2")
        with pytest.raises(ValueError):
            segment_dynamic_programming(np.array([]), "l2")
        with pytest.raises(ValueError):
            segment_dynamic_programming(
                y, "l2", n_segments=2, time=np.arange(600.0)[::-1]
            )
        with pytest.raises(ValueError):
            segment_dynamic_programming(y, "l2", n_segments=2, min_segment_size=0)
        with pytest.raises(ValueError):
            segment_dynamic_programming(
                np.ones(200), "l2", max_segments=3, penalty="bic_effective"
            )
        r = segment_dynamic_programming(
            y, "gaussian", max_segments=3, penalty="bic_effective", min_segment_size=10
        )
        assert r.metadata["n_eff"] is not None and r.metadata["tau_int"] is not None
        r = segment_dynamic_programming(
            np.arange(5.0), "l2", max_segments=3, penalty="bic", min_segment_size=10
        )
        assert r.status == STATUS_NO_ADMISSIBLE
        with pytest.raises(ValueError):
            penalty_value("bic", 2, 100, 1, cost_scale="weird")

    def test_api_edge_paths(self):
        y = exp_transient()
        with pytest.raises(ValueError):
            detect_steady_state(y, method="mser", time=np.arange(3.0))
        r = detect_steady_state(
            np.random.default_rng(0).normal(size=60),
            method="dp",
            n_segments=5,
            min_segment_size=30,
            checks={"slope": 1.0},
        )
        assert (
            r.status == STATUS_NO_ADMISSIBLE and r.validation is None
        )  # nothing to validate
        # search_next: first candidate keeps too few samples, an earlier local minimum keeps enough
        r = locate_and_validate(
            y,
            method="suffix",
            n_blocks=20,
            step=5,
            checks={"min_samples": 700},
            search_next=True,
            max_candidates=8,
        )
        assert "validation_trials" in r.metadata
        if r.status == STATUS_ACCEPTED:
            assert (
                r.n_retained >= 700
                and r.metadata["validation_trials"][-1]["accepted"] is True
            )
            assert (
                r.validation.accepted is True
                and "validation_n_samples" in r.diagnostics
            )
        # serialization fallbacks
        from quends.steady_state.api import _jsonable

        assert _jsonable(np.bool_(True)) is True and _jsonable(np.int64(3)) == 3
        assert _jsonable(object()).startswith("<object")
        assert _jsonable({"a": (1, 2)}) == {"a": [1, 2]}
        term = detect_terminal_segment_dp(y, step=5)
        d = result_to_dict(term)
        assert "objective_curve" not in d["metadata"] and "segmentation" in d
        json.dumps(d)
        assert len(results_to_dataframe([term, term])) == 2

    def test_result_helpers(self):
        y = exp_transient(n=600)
        term = detect_terminal_segment_dp(y, step=5, time=np.arange(600.0))
        rec = term.to_record()
        assert rec["segmentation_n_segments"] == term.segmentation.n_segments
        assert isinstance(term.to_dict(), dict) and isinstance(
            term.segmentation.to_dict(), dict
        )
        assert (
            isinstance(term.autocorrelation.to_dict(), dict)
            if term.autocorrelation
            else True
        )
        v = validate_steady_state(y, 100)
        assert isinstance(v.to_dict(), dict)
        rej = SteadyStateResult(
            status=STATUS_REJECTED,
            method="x",
            candidate_index=5,
            candidate_time=None,
            start_index=None,
            start_time=None,
            accepted=False,
            objective_value=None,
            n=10,
            diagnostics={"weird": [1, 2, 3]},
        )
        assert rej.retained_fraction is None and rej.n_discarded is None
        flat = rej.to_record()
        vals = [v for k, v in flat.items() if k.endswith("weird")]
        assert len(vals) == 1 and str(vals[0]) == "[1, 2, 3]"
        assert results_to_records({"m": rej})[0]["member"] == "m"

    def test_validation_edge_paths(self):
        with pytest.raises(ValueError):
            validate_steady_state(np.ones((4, 4)), 0)
        v = validate_steady_state(
            np.ones(50), 0, checks={"adf_pvalue": 0.05, "kpss_pvalue": 0.05}
        )
        assert (
            v.accepted is False
        )  # degenerate (constant) suffix: tests return NaN and fail their gates
        v = validate_steady_state(ar1(80, 0.3, 1), 0, block_width=10_000)
        assert (
            v.diagnostics["block_width"] is None
            and "block_width_error" in v.diagnostics
        )

    def test_trim_adapter_error_paths(self):
        from types import SimpleNamespace

        strat = DynamicProgrammingTrimStrategy(detector="suffix")
        with pytest.raises(ValueError, match="time"):
            strat._preprocess(
                SimpleNamespace(data=pd.DataFrame({"Q": [1.0, 2.0]})), "Q"
            )
        ds = DataStream(pd.DataFrame({"time": np.arange(100.0), "Q": ar1(100, 0.3, 2)}))
        late = DynamicProgrammingTrimStrategy(detector="mser", start_time=1e9)
        out = TrimDataStreamOperation(strategy=late)(ds, column_name="Q")
        assert len(out.data) == 0 and late.last_result is None
        tiny = DataStream(pd.DataFrame({"time": np.arange(3.0), "Q": [1.0, 2.0, 3.0]}))
        short = DynamicProgrammingTrimStrategy(
            detector="suffix", detector_kwargs={"block_width": 2, "objective": "core3"}
        )
        out = TrimDataStreamOperation(strategy=short)(tiny, column_name="Q")
        assert len(out.data) == 0 and "reason=" in out.trim_metadata["message"]
        assert out.trim_metadata["status"] == STATUS_INSUFFICIENT_DATA

    def test_mser_and_terminal_misc(self):
        y = exp_transient(n=400)
        with pytest.raises(ValueError):
            mser(y, time=np.arange(3.0))
        with pytest.raises(ValueError):
            mser(np.ones((2, 2)))
        r = detect_terminal_segment_dp(
            y, step=4, penalty="bic_effective", tau_info=estimate_autocorrelation(y)
        )
        assert r.metadata["n_eff"] == pytest.approx(estimate_autocorrelation(y).ess)
        assert (
            detect_terminal_segment_dp(y, step=4, min_index=100).candidate_index >= 100
        )


# --------------------------------------------------------------------------- #
# tau_int: transient bias, tail estimate, refinement loop
# --------------------------------------------------------------------------- #
from quends.steady_state import api as api_mod  # noqa: E402
from quends.steady_state.autocorrelation import (  # noqa: E402
    DEFAULT_TAIL_FRACTION,
    estimate_autocorrelation_tail,
    tau_to_width,
)


def _valid_tau(tau, n=1200, start=0):
    return AutocorrelationInfo(
        tau_int=float(tau),
        ess=n / tau,
        n=n,
        max_lag=300,
        method="test",
        valid=True,
        window_start=start,
    )


class TestTauTransientBias:
    def test_whole_record_inflated_tail_is_not(self):
        noise = ar1(1200, 0.6, 100)
        y = 5 * np.exp(-np.arange(1200) / 80) + noise
        whole = estimate_autocorrelation(y).tau_int
        tail = estimate_autocorrelation_tail(y)
        true = estimate_autocorrelation(noise).tau_int
        assert whole > 5 * tail.tau_int
        assert tail.window_start == 600 and tail.n == 600
        assert abs(tail.tau_int - true) / true < 0.5

    def test_start_and_tail_fraction(self):
        y = ar1(1000, 0.5, 3)
        a = estimate_autocorrelation(y, start=500)
        b = estimate_autocorrelation_tail(y)
        assert (
            a.tau_int == pytest.approx(b.tau_int)
            and a.window_start == b.window_start == 500
        )
        assert DEFAULT_TAIL_FRACTION == 0.5
        assert estimate_autocorrelation_tail(y, tail_fraction=1.0).window_start == 0
        assert estimate_autocorrelation(y, start=1000).valid is False
        for bad in (0.0, 1.5, -0.1):
            with pytest.raises(ValueError):
                estimate_autocorrelation_tail(y, tail_fraction=bad)
        with pytest.raises(ValueError):
            estimate_autocorrelation(y, start=1001)
        assert tau_to_width(0.3) == 1 and tau_to_width(4.4) == 4

    def test_resolve_block_width_auto(self):
        y = exp_transient(seed=100)
        w, info = resolve_block_width(y, "auto")
        assert info.window_start == 600 and w == tau_to_width(info.tau_int) and w <= 8
        given = _valid_tau(12.0)
        w2, info2 = resolve_block_width(y, "auto", tau_info=given)
        assert w2 == 12 and info2 is given
        bad = AutocorrelationInfo(1.0, 10.0, 10, 2, "x", False, "r")
        with pytest.raises(ValueError):
            resolve_block_width(y, "auto", tau_info=bad)
        assert resolve_block_width(y, 7, tau_info=given) == (7, None)

    def test_dp_auto_settings(self):
        y = exp_transient(seed=100)
        r = segment_dynamic_programming(
            y,
            "gaussian",
            max_segments=4,
            penalty="bic",
            block_width="auto",
            min_segment_size="auto",
        )
        md = r.metadata
        assert md["tau_window_start"] == 600 and md["block_width"] == tau_to_width(
            md["tau_int"]
        )
        assert md["min_segment_size_requested"] == "auto"
        assert md["min_segment_size_samples"] == math.ceil(10 * md["tau_int"])
        with pytest.raises(ValueError):
            segment_dynamic_programming(y, "l2", n_segments=2, min_segment_size="big")
        bad = AutocorrelationInfo(1.0, 10.0, 10, 2, "x", False, "r")
        with pytest.raises(ValueError):
            segment_dynamic_programming(
                y, "l2", n_segments=2, min_segment_size="auto", tau_info=bad
            )
        e = segment_dynamic_programming(
            y,
            "gaussian",
            max_segments=3,
            penalty="bic_effective",
            min_segment_size=40,
            tau_info=_valid_tau(4.0, n=600, start=600),
        )
        assert e.metadata["n_eff"] == pytest.approx(
            1200 / 4.0
        )  # whole record, not the window's ess

    def test_suffix_mser_terminal_use_tau(self):
        y = exp_transient(seed=100)
        r = detect_steady_state_suffix(
            y, objective="core3", n_blocks=20, tau_info=_valid_tau(30.0)
        )
        assert r.metadata["min_suffix_size"] == 20 * 30
        r = detect_steady_state_suffix(y, objective="core3", n_blocks=20)
        assert r.autocorrelation.window_start == 600
        m = mser(y, batch_size="auto")
        assert (
            m.metadata["batch_size"] == tau_to_width(m.autocorrelation.tau_int)
            and m.autocorrelation.window_start == 600
        )
        t = detect_terminal_segment_dp(
            y, step=5, penalty="bic_effective", tau_info=_valid_tau(4.0, n=600)
        )
        assert t.metadata["n_eff"] == pytest.approx(1200 / 4.0)
        t = detect_terminal_segment_dp(y, step=5, penalty="bic_effective")
        assert t.autocorrelation.window_start == 600


class TestTauRefinement:
    def test_recorded_and_converged(self):
        y = exp_transient(seed=100)
        r = detect_steady_state(y, method="suffix", objective="core3", n_blocks=20)
        tr = r.metadata["tau_refinement"]
        assert (
            tr["converged"] is True
            and tr["note"] is None
            and 1 <= len(tr["iterations"]) <= 5
        )
        first = tr["iterations"][0]
        assert first["tau_window_start"] == 600 and first["candidate_index"] is not None
        assert 2.0 < r.autocorrelation.tau_int < 7.0
        assert (
            r.to_record()["autocorrelation_window_start"]
            == r.autocorrelation.window_start
        )

    def test_refinement_extends_window_only(self):
        y = exp_transient(seed=100)
        r = detect_steady_state(
            y, method="suffix", objective="core3"
        )  # fixed width: late pick
        tr = r.metadata["tau_refinement"]
        assert r.candidate_index > 600 and tr["start_inside_tail_window"] is True
        assert all(h["refine_window_start"] <= 600 for h in tr["iterations"])
        assert r.autocorrelation.tau_int > 2.0  # not collapsed to 1 on a tiny window

    def test_max_iter_and_validation(self):
        y = exp_transient(seed=101)
        r = detect_steady_state(y, method="mser", batch_size="auto", tau_max_iter=1)
        assert len(r.metadata["tau_refinement"]["iterations"]) == 1
        for bad in (0, 1.5, True):
            with pytest.raises(ValueError):
                detect_steady_state(
                    y, method="mser", batch_size="auto", tau_max_iter=bad
                )
        r = detect_steady_state(
            y, method="suffix", objective="core3", n_blocks=20, tau_tail_fraction=0.25
        )
        assert r.metadata["tau_refinement"]["tail_fraction"] == 0.25
        assert r.metadata["tau_refinement"]["iterations"][0]["tau_window_start"] == 900

    def test_only_when_tau_matters(self):
        y = exp_transient(seed=101, n=600)
        assert "tau_refinement" not in detect_steady_state(y, method="mser").metadata
        assert (
            "tau_refinement"
            not in detect_steady_state(y, method="dp", cost="l2", n_segments=2).metadata
        )
        assert (
            "tau_refinement"
            not in detect_steady_state(
                y, method="suffix", block_width=10, objective="core3"
            ).metadata
        )
        assert (
            "tau_refinement"
            not in detect_steady_state(
                y,
                method="suffix",
                n_blocks=10,
                objective="core3",
                tau_info=_valid_tau(3.0),
            ).metadata
        )
        u = api_mod._uses_tau
        assert (
            u("suffix", {})
            and u("suffix", {"n_blocks": 5})
            and not u("suffix", {"n_blocks": 5, "min_suffix_size": 50})
        )
        assert (
            u("dp", {"block_width": "auto"})
            and u("dp", {"penalty": "bic_effective"})
            and u("dp", {"min_segment_size": "auto"})
        )
        assert (
            not u("dp", {}) and u("mser", {"batch_size": "auto"}) and not u("mser", {})
        )
        assert (
            u("terminal_dp", {"penalty": "bic_effective"})
            and not u("terminal_dp", {})
            and not u("other", {})
        )

    def test_not_converged_and_invalid_paths(self, monkeypatch):
        y = exp_transient(seed=101)
        taus = iter([3.0, 9.0, 3.0, 9.0, 3.0, 9.0, 3.0, 9.0])

        def alternating(arr, *, start=0, **_):
            return _valid_tau(next(taus), start=start)

        monkeypatch.setattr(api_mod, "estimate_autocorrelation", alternating)
        r = detect_steady_state(y, method="mser", batch_size="auto", tau_max_iter=3)
        tr = r.metadata["tau_refinement"]
        assert (
            tr["converged"] is False
            and "not converged" in tr["note"]
            and len(tr["iterations"]) == 3
        )

        monkeypatch.setattr(
            api_mod,
            "estimate_autocorrelation",
            lambda arr, *, start=0, **_: AutocorrelationInfo(
                1.0, 1.0, 1, 1, "x", False, "too short", start
            ),
        )
        r = detect_steady_state(y, method="mser", batch_size="auto")
        assert (
            "invalid" in r.metadata["tau_refinement"]["note"]
            and r.metadata["tau_refinement"]["converged"] is False
        )

    def test_no_candidate_path(self):
        r = detect_steady_state(
            ar1(30, 0.3, 1), method="suffix", objective="core3", n_blocks=20
        )
        assert (
            r.candidate_index is None
            and "no candidate" in r.metadata["tau_refinement"]["note"]
        )

    def test_passthrough_datastream_and_cli(self, tmp_path, capsys):
        ds = DataStream(
            pd.DataFrame({"time": np.arange(1200) * 0.5, "Q": exp_transient(seed=100)})
        )
        assert (
            "tau_refinement"
            in ds.detect_steady_state("Q", method="suffix", n_blocks=20).metadata
        )
        out = ds.trim(
            "Q",
            method="dp",
            detector="mser",
            detector_kwargs={"batch_size": "auto", "tau_max_iter": 2},
        )
        assert "tau_refinement" in out.trim_metadata["steady_state_result"].metadata
        from quends.cli import main

        csv = tmp_path / "s.csv"
        pd.DataFrame(
            {"time": np.arange(1200) * 0.5, "Q": exp_transient(seed=100)}
        ).to_csv(csv, index=False)
        assert (
            main(
                [
                    "steady-state",
                    str(csv),
                    "Q",
                    "--n-blocks",
                    "20",
                    "--tau-max-iter",
                    "2",
                ]
            )
            == 0
        )


# --------------------------------------------------------------------------- #
# noise-variance estimate and parameter counts (SSE-scale penalty fixes)
# --------------------------------------------------------------------------- #
from quends.steady_state.costs import noise_variance_lag  # noqa: E402


class TestNoiseVarianceAndParamCounts:
    @pytest.mark.parametrize("phi", [0.0, 0.6, 0.9])
    def test_marginal_variance_under_autocorrelation(self, phi):
        ys = [ar1(4000, phi, s) for s in range(4)]
        true = 1.0 / (1.0 - phi**2)
        est = np.mean([robust_noise_variance(y) for y in ys])
        assert abs(est - true) / true < 0.15
        if phi >= 0.6:  # the classical lag-1 estimate is badly biased low
            assert np.mean([robust_noise_variance(y, lag=1) for y in ys]) < 0.5 * true

    def test_lag_choice_and_validation(self):
        y = ar1(2000, 0.6, 1)
        assert noise_variance_lag(y) == math.ceil(
            2 * estimate_autocorrelation_tail(y).tau_int
        )
        assert noise_variance_lag(np.ones(50)) == 1
        with pytest.raises(ValueError):
            robust_noise_variance(y, lag=0)
        assert robust_noise_variance(np.arange(5.0), lag=100) > 0  # lag clipped to n-1

    def test_robust_to_level_shift(self):
        rng = np.random.default_rng(0)
        y = np.concatenate([rng.normal(0, 1, 600), rng.normal(5, 1, 600)])
        assert abs(robust_noise_variance(y) - 1.0) < 0.15

    def test_param_count_rule(self):
        expected = {
            ("l2", False): 1,
            ("l2", True): 2,
            ("huber", False): 1,
            ("huber", True): 2,
            ("linear", False): 2,
            ("linear", True): 3,
        }
        for (name, ll), d in expected.items():
            assert build_segment_cost(name, loglik=ll).n_params == d
        assert (
            PolynomialTrendCost(2).n_params == 3
            and PolynomialTrendCost(2, loglik=True).n_params == 4
        )
        assert GaussianCost().n_params == 2 and ARCost(order=1).n_params == 3

    def test_dp_records_lag(self):
        y = two_level()
        r = segment_dynamic_programming(
            y, "l2", max_segments=3, penalty="bic", min_segment_size=20
        )
        assert r.metadata["noise_variance_lag"] == noise_variance_lag(y)
        g = segment_dynamic_programming(
            y, "gaussian", max_segments=3, penalty="bic", min_segment_size=20
        )
        assert (
            g.metadata["noise_variance_lag"] is None
            and g.metadata["noise_variance_for_penalty"] is None
        )


# --------------------------------------------------------------------------- #
# penalty="bic_tau"
# --------------------------------------------------------------------------- #
class TestBicTau:
    def test_formula_and_validation(self):
        # tau * K * d * log(n_eff) with n_eff = n / tau -- NOT log n (see penalty_value)
        assert penalty_value("bic_tau", 3, 1000, 2, tau_int=4.0) == pytest.approx(
            4.0 * 3 * 2 * math.log(1000 / 4.0)
        )
        assert penalty_value(
            "bic_tau", 2, 100, 1, tau_int=2.0, cost_scale="sse", noise_variance=3.0
        ) == pytest.approx(3.0 * 2.0 * 2 * math.log(50.0))
        for bad in (None, 0.5, float("nan")):
            with pytest.raises(ValueError):
                penalty_value("bic_tau", 2, 100, 1, tau_int=bad)
        with pytest.raises(
            ValueError, match="n_eff"
        ):  # no independent information left
            penalty_value("bic_tau", 2, 100, 1, tau_int=150.0)

    def test_low_ess_does_not_force_one_segment(self):
        """Regression: tau*K*d*log(n) over-penalised at low ESS and collapsed to K=1.

        A strongly correlated 1000-sample record (ESS ~ 10) with an obvious level
        change must still be split. The old formula returned K=1, reported as
        start=0 -- a non-detection that looked like an early steady state.
        """
        slow = np.repeat(ar1(20, 0.3, 5), 50)[:1000]
        y = slow + np.r_[np.zeros(600), 4 * np.ones(400)]
        assert (
            estimate_autocorrelation_tail(y).tau_int > 20
        ), "fixture not correlated enough"
        r = segment_dynamic_programming(
            y,
            "gaussian",
            max_segments=6,
            penalty="bic_tau",
            min_segment_size=10,
            step=4,
        )
        assert r.n_segments >= 2 and r.last_segment_start > 0
        assert r.metadata["penalty_n_eff"] == pytest.approx(
            1000 / r.metadata["penalty_tau_int"]
        )

    @pytest.mark.parametrize("cost", ["l2", "linear", "gaussian"])
    def test_stationary_autocorrelated_is_one_segment(self, cost):
        for s in (12, 13):
            r = segment_dynamic_programming(
                ar1(1200, 0.6, s),
                cost,
                max_segments=6,
                penalty="bic_tau",
                min_segment_size=20,
                step=2,
            )
            assert r.n_segments == 1
            b = segment_dynamic_programming(
                ar1(1200, 0.6, s),
                cost,
                max_segments=6,
                penalty="bic",
                min_segment_size=20,
                step=2,
            )
            assert b.n_segments > 1  # plain BIC over-segments the same record

    def test_real_jump_still_found(self):
        y = np.r_[np.zeros(600), 3 * np.ones(600)] + ar1(1200, 0.6, 20)
        r = segment_dynamic_programming(
            y, "linear", max_segments=6, penalty="bic_tau", min_segment_size=20, step=2
        )
        assert r.n_segments == 2 and abs(r.breakpoints[0] - 600) <= 10

    def test_tau_source_and_metadata(self):
        y = ar1(1200, 0.6, 12)
        r = segment_dynamic_programming(
            y, "gaussian", max_segments=3, penalty="bic_tau", min_segment_size=20
        )
        assert r.metadata["penalty_tau_int"] == pytest.approx(
            estimate_autocorrelation_tail(y).tau_int
        )
        g = segment_dynamic_programming(
            y,
            "gaussian",
            max_segments=3,
            penalty="bic_tau",
            min_segment_size=20,
            tau_info=_valid_tau(7.0),
        )
        assert g.metadata["penalty_tau_int"] == 7.0
        assert g.metadata["penalty_n_eff"] == pytest.approx(1200 / 7.0)
        assert g.penalty_value == pytest.approx(
            7.0 * g.n_segments * 2 * math.log(1200 / 7.0)
        )
        assert (
            segment_dynamic_programming(
                y, "gaussian", n_segments=2, penalty="bic"
            ).metadata["penalty_tau_int"]
            is None
        )

    def test_refused_combinations(self):
        y = ar1(300, 0.5, 1)
        with pytest.raises(ValueError, match="already models"):
            segment_dynamic_programming(y, "ar", max_segments=3, penalty="bic_tau")
        with pytest.raises(ValueError, match="double-counts"):
            segment_dynamic_programming(
                y, "l2", max_segments=3, penalty="bic_tau", block_width=5
            )
        bad = AutocorrelationInfo(1.0, 10.0, 10, 2, "x", False, "r")
        with pytest.raises(ValueError):
            segment_dynamic_programming(
                y, "l2", max_segments=3, penalty="bic_tau", tau_info=bad
            )

    def test_terminal_dp(self):
        y = np.concatenate(
            [np.linspace(10, 4, 200), np.linspace(4, 0.5, 150), ar1(650, 0.5, 11)]
        )
        r = detect_terminal_segment_dp(y, step=5, penalty="bic_tau")
        f = r.metadata["penalty_tau_factors"]
        assert (
            r.candidate_index == 350 and f["terminal"] == 1.0 and f["transient"] > 1.0
        )
        g = detect_terminal_segment_dp(
            y,
            step=5,
            penalty="bic_tau",
            terminal_cost="gaussian",
            tau_info=_valid_tau(3.0),
        )
        assert g.metadata["penalty_tau_factors"] == {"transient": 3.0, "terminal": 3.0}
        assert (
            detect_terminal_segment_dp(y, step=5).metadata["penalty_tau_factors"]
            is None
        )
        bad = AutocorrelationInfo(1.0, 10.0, 10, 2, "x", False, "r")
        with pytest.raises(ValueError):
            detect_terminal_segment_dp(y, step=5, penalty="bic_tau", tau_info=bad)

    def test_api_refinement_and_cli(self, tmp_path):
        assert api_mod._uses_tau("dp", {"penalty": "bic_tau"}) and api_mod._uses_tau(
            "terminal_dp", {"penalty": "bic_tau"}
        )
        y = ar1(1200, 0.6, 14)
        r = detect_steady_state(
            y,
            method="dp",
            cost="linear",
            max_segments=4,
            penalty="bic_tau",
            min_segment_size=20,
            step=2,
        )
        assert r.candidate_index == 0 and "tau_refinement" in r.metadata
        from quends.cli import main

        csv = tmp_path / "s.csv"
        pd.DataFrame({"time": np.arange(1200.0), "Q": y}).to_csv(csv, index=False)
        assert (
            main(
                [
                    "steady-state",
                    str(csv),
                    "Q",
                    "--method",
                    "dp",
                    "--cost",
                    "linear",
                    "--penalty",
                    "bic_tau",
                    "--step",
                    "4",
                ]
            )
            == 0
        )


# --------------------------------------------------------------------------- #
# TrendARCost: trend + AR(p) in one segment model
# --------------------------------------------------------------------------- #
from quends.steady_state import TrendARCost  # noqa: E402


def ar1_sd(n, phi, seed, sd):
    r = np.random.default_rng(seed)
    e = r.normal(size=n) * sd
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


class TestTrendARCost:
    def test_degree_zero_reproduces_ar_cost(self):
        y = ar1(500, 0.7, 1)
        a = TrendARCost(degree=0, order=1).fit(y)
        b = ARCost(order=1).fit(y)
        for s, e in [(0, 500), (37, 211), (100, 160)]:
            assert a.cost(s, e) == pytest.approx(b.cost(s, e), rel=1e-8)
        assert a.min_size == b.min_size

    def test_attributes_and_registry(self):
        c = build_segment_cost("trend_ar")
        assert isinstance(c, TrendARCost) and c.name == "trend_ar"
        assert (
            c.cost_scale == "neg2loglik"
            and c.handles_autocorrelation
            and c.requires_time
        )
        assert (c.degree, c.order, c.n_params, c.min_size) == (1, 1, 4, 8)
        for (d, o), (npar, msize) in {
            (0, 1): (3, 6),
            (1, 2): (5, 10),
            (2, 1): (5, 10),
        }.items():
            cc = TrendARCost(degree=d, order=o)
            assert (cc.n_params, cc.min_size) == (npar, msize)
        assert "trend_ar" in COST_REGISTRY and c.parameters["degree"] == 1

    def test_batch_bounds_and_validation(self):
        y = ar1(400, 0.5, 2)
        c = TrendARCost().fit(y)
        starts = np.array([0, 50, 200])
        np.testing.assert_allclose(
            c.cost_batch(starts, 400), [c.cost(int(s), 400) for s in starts], rtol=1e-9
        )
        assert c.cost(390, 395) == math.inf  # below min_size
        with pytest.raises(IndexError):
            c.cost(-1, 100)
        for bad in (
            dict(degree=-1),
            dict(degree=4),
            dict(degree=1.5),
            dict(order=0),
            dict(variance_floor=0.0),
        ):
            with pytest.raises(ValueError):
                TrendARCost(**bad)

    def test_diagnostics_recover_trend_and_phi(self):
        y = np.linspace(0, 10, 400) + ar1(400, 0.5, 2)
        d = TrendARCost().fit(y).diagnostics(0, 400)
        assert set(d) == {
            "trend_coefficients",
            "phi",
            "sigma2",
            "n_rows",
            "rss",
            "trend_slope",
        }
        assert len(d["trend_coefficients"]) == 2 and len(d["phi"]) == 1
        assert 0.3 < d["phi"][0] < 0.7 and d["sigma2"] > 0 and d["n_rows"] == 399
        # coefficients are short-run: the implied trend slope is beta / (1 - sum phi).
        # In rescaled time ([-1, 1] over the record) that is half the total rise, 5.
        long_run = d["trend_coefficients"][1] / (1.0 - sum(d["phi"]))
        assert long_run == pytest.approx(5.0, rel=0.25)
        assert d["trend_slope"] == pytest.approx(long_run)
        assert "trend_slope" not in TrendARCost(degree=0).fit(y).diagnostics(0, 400)

    @pytest.mark.parametrize(
        "name,make,k_true,cut",
        [
            ("stationary", lambda s: ar1(600, 0.6, s), 1, None),
            (
                "level jump",
                lambda s: np.r_[np.zeros(300), 3 * np.ones(300)] + ar1(600, 0.6, s),
                2,
                300,
            ),
            (
                "variance change",
                lambda s: ar1_sd(600, 0.6, s, np.r_[np.ones(300), 2 * np.ones(300)]),
                2,
                300,
            ),
            (
                "phi change",
                lambda s: np.r_[
                    ar1(300, 0.9, s),
                    ar1(300, 0.3, s + 1000)
                    * math.sqrt((1 / (1 - 0.81)) / (1 / (1 - 0.09))),
                ],
                2,
                300,
            ),
            (
                "ramp then flat",
                lambda s: np.r_[np.linspace(10, 0, 150), np.zeros(450)]
                + ar1(600, 0.6, s),
                2,
                150,
            ),
        ],
    )
    def test_recovers_every_change_type(self, name, make, k_true, cut):
        for seed in (100, 101):
            r = segment_dynamic_programming(
                make(seed),
                "trend_ar",
                max_segments=4,
                penalty="bic",
                min_segment_size=20,
                step=4,
            )
            assert r.n_segments == k_true, name
            if cut is not None:
                assert abs(r.breakpoints[-1] - cut) <= 30, name

    def test_needs_no_tau_correction(self):
        y = ar1(600, 0.6, 12)
        with pytest.raises(ValueError, match="already models"):
            segment_dynamic_programming(
                y, "trend_ar", max_segments=3, penalty="bic_tau"
            )
        with pytest.warns(UserWarning):  # blocking would correct twice
            segment_dynamic_programming(
                y, "trend_ar", max_segments=2, penalty="bic", block_width=3, step=2
            )
        r = detect_steady_state(
            y,
            method="dp",
            cost="trend_ar",
            max_segments=3,
            penalty="bic",
            min_segment_size=20,
            step=4,
        )
        assert r.candidate_index == 0 and "tau_refinement" not in r.metadata


# --------------------------------------------------------------------------- #
# S. Unified trim API: ``method=`` names the detector, options are flat
# --------------------------------------------------------------------------- #
class TestS_UnifiedTrimAPI:
    """``trim(method=...)`` and ``detect_steady_state(method=...)`` share one
    vocabulary, and detector options are written flat instead of nested in
    ``detector_kwargs``."""

    @pytest.mark.parametrize(
        "method,detector",
        [
            ("suffix", "suffix"),
            ("dp", "dp"),
            ("dynamic_programming", "dp"),
            ("segmentation", "dp"),
            ("terminal_dp", "terminal_dp"),
            ("terminal", "terminal_dp"),
            ("mser", "mser"),
        ],
    )
    def test_method_names_the_detector(self, method, detector):
        strategy = build_trim_strategy(method)
        assert isinstance(strategy, DynamicProgrammingTrimStrategy)
        assert strategy.detector == detector

    def test_classical_methods_unaffected(self):
        assert isinstance(build_trim_strategy("std"), QuantileTrimStrategy)
        assert build_trim_strategy("std").window_size == 10  # None -> default
        assert build_trim_strategy("std", window_size=25).window_size == 25

    def test_flat_detector_kwargs_reach_the_detector(self):
        strategy = build_trim_strategy(
            "dp", cost="gaussian", penalty="bic_tau", min_segment_size=20, step=4
        )
        assert strategy.detector_kwargs == {
            "cost": "gaussian",
            "penalty": "bic_tau",
            "min_segment_size": 20,
            "step": 4,
        }

    def test_adapter_options_are_not_forwarded_to_the_detector(self):
        strategy = build_trim_strategy(
            "dp",
            cost="l2",
            checks={"min_ess": 10},
            require_stationary=True,
            drop_leading_nonpositive=True,
            validation_kwargs={"tail_fraction": 0.5},
        )
        assert strategy.detector_kwargs == {"cost": "l2"}
        assert strategy.checks == {"min_ess": 10}
        assert strategy.require_stationary and strategy.drop_leading_nonpositive
        assert strategy.validation_kwargs == {"tail_fraction": 0.5}

    def test_legacy_nested_form_still_works(self, stream):
        flat = stream.trim("Q", method="mser", batch_size="auto")
        nested = stream.trim(
            "Q", method="dp", detector="mser", detector_kwargs={"batch_size": "auto"}
        )
        assert len(flat.data) > 0 and flat.data.equals(nested.data)

    def test_legacy_detector_overrides_method(self):
        assert build_trim_strategy("dp", detector="mser").detector == "mser"

    def test_flat_keyword_beats_nested_dict(self):
        strategy = build_trim_strategy(
            "dp", detector_kwargs={"step": 64, "cost": "l2"}, step=4
        )
        assert strategy.detector_kwargs == {"step": 4, "cost": "l2"}

    def test_suffix_window_size_defaults_to_auto(self, stream):
        """``window_size=None`` must stay 'auto' block width, not the classical 10."""
        auto = stream.trim("Q", method="suffix", objective="core3")
        explicit = stream.trim("Q", method="suffix", objective="core3", window_size=25)
        auto_width = auto.trim_metadata["steady_state_result"].metadata["block_width"]
        assert auto_width != 10 and auto_width != 25
        assert (
            explicit.trim_metadata["steady_state_result"].metadata["block_width"] == 25
        )

    @pytest.mark.parametrize(
        "method,kwargs",
        [
            ("suffix", {"n_blocks": 20}),
            ("dp", {"cost": "gaussian"}),
            ("terminal_dp", {}),
            ("mser", {}),
        ],
    )
    def test_trim_and_detect_agree_on_the_start(self, stream, method, kwargs):
        detected = stream.detect_steady_state("Q", method=method, **kwargs)
        trimmed = stream.trim("Q", method=method, **kwargs)
        assert trimmed.trim_metadata["candidate_index"] == detected.candidate_index

    def test_unknown_method_lists_both_families(self):
        with pytest.raises(ValueError) as exc:
            build_trim_strategy("nope")
        message = str(exc.value)
        for name in ("std", "mean_variation", "suffix", "dp", "terminal_dp", "mser"):
            assert f"'{name}'" in message

    def test_ensemble_trim_forwards_detector_options(self, stream):
        from quends.base.ensemble import Ensemble

        ens = Ensemble([stream, stream])
        flat = ens.trim("Q", method="dp", cost="gaussian", penalty="bic_tau", step=4)
        assert len(flat.data_streams) == 2
        nested = ens.trim(
            "Q",
            method="dp",
            detector="dp",
            detector_kwargs={"cost": "gaussian", "penalty": "bic_tau", "step": 4},
        )
        assert flat.data_streams[0].data.equals(nested.data_streams[0].data)

    def test_ensemble_batch_size_alias_only_for_classical(self, stream):
        from quends.base.ensemble import Ensemble

        ens = Ensemble([stream, stream])
        # classical: batch_size is the deprecated spelling of window_size
        assert len(ens.trim("Q", method="std", batch_size=25).data_streams) == 2
        # detector: batch_size belongs to MSER and must reach it untouched
        trimmed = ens.trim("Q", method="mser", batch_size="auto")
        assert len(trimmed.data_streams) == 2
