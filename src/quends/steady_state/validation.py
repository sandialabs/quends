"""Steady-state validation (gating) — separate from candidate generation.

A locator proposes ``t*``; :func:`validate_steady_state` then asks whether the
suffix ``y[t*:]`` actually satisfies the definition of a steady state. Every
diagnostic is always computed and returned; a check is *gated* only when the
caller supplies a threshold for it in ``checks``. There are no built-in
threshold values — they require calibration and must be given explicitly.

Gated checks and their direction:

===============  ===========================================  =========
name             diagnostic                                   passes if
===============  ===========================================  =========
``slope``        :func:`~.suffix.slope_stability`             ``<=``
``cusum``        :func:`~.suffix.cusum_stability`             ``<=``
``mean``         :func:`~.suffix.block_mean_stability`        ``<=``
``variance``     :func:`~.suffix.block_variance_stability`    ``<=``
``acf``          :func:`~.suffix.acf_stability`               ``<=``
``huber``        :func:`~.suffix.huber_suffix`                ``<=``
``min_samples``  number of samples in the suffix              ``>=``
``min_ess``      effective sample size of the suffix          ``>=``
``adf_pvalue``   ADF p-value (unit-root null) — optional      ``<=``
``kpss_pvalue``  KPSS p-value (stationary null) — optional    ``>=``
===============  ===========================================  =========

ADF/KPSS are optional because their p-values saturate and depend strongly on
sample size; they are not run unless requested or thresholded.

A rejected candidate is reported as rejected. Nothing here searches for a
different candidate — that is a caller decision (see
:func:`~.api.locate_and_validate` with ``search_next=True``).
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional, Union

import numpy as np

from .autocorrelation import estimate_autocorrelation, resolve_block_width
from .results import ValidationResult
from .suffix import (
    acf_stability,
    block_mean_stability,
    block_variance_stability,
    cusum_stability,
    huber_suffix,
    slope_stability,
)

LE_CHECKS = ("slope", "cusum", "mean", "variance", "acf", "huber", "adf_pvalue")
GE_CHECKS = ("min_samples", "min_ess", "kpss_pvalue")
VALID_CHECKS = LE_CHECKS + GE_CHECKS


def _adf_pvalue(x: np.ndarray) -> float:
    from statsmodels.tsa.stattools import adfuller

    try:
        return float(adfuller(x, autolag="AIC")[1])
    except (
        Exception
    ):  # noqa: BLE001 - statsmodels raises assorted errors on degenerate input
        return math.nan


def _kpss_pvalue(x: np.ndarray) -> float:
    from statsmodels.tsa.stattools import kpss

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # KPSS warns when p is off its table
            return float(kpss(x, regression="c", nlags="auto")[1])
    except Exception:  # noqa: BLE001
        return math.nan


def validate_steady_state(
    y,
    start_index: int,
    *,
    checks: Optional[Dict[str, float]] = None,
    block_width: Union[int, str, None] = "auto",
    acf_lags: int = 10,
    huber_delta: float = 1.345,
    eps: float = 1e-12,
    run_adf: bool = False,
    run_kpss: bool = False,
) -> ValidationResult:
    """Compute steady-state diagnostics on ``y[start_index:]`` and apply gates.

    Parameters
    ----------
    y : array-like
        Full 1-D series.
    start_index : int
        Proposed steady-state start.
    checks : dict, optional
        ``{check_name: threshold}``. Only these are gated. ``None`` or empty
        means diagnostics only, and ``accepted`` will be ``None``.
    block_width : int, "auto" or None
        Block width for the block diagnostics, resolved on the **suffix**
        (``"auto"`` = ``round(tau_int)`` of the suffix). ``None`` skips the
        block diagnostics (they are reported as NaN).
    acf_lags, huber_delta, eps :
        Passed to the corresponding diagnostics.
    run_adf, run_kpss : bool
        Force the optional stationarity tests even when not thresholded.

    Returns
    -------
    ValidationResult
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 1:
        raise ValueError("y must be 1-D.")
    n = int(y.size)
    if not (0 <= int(start_index) < n):
        raise IndexError(f"start_index={start_index} outside [0, {n}).")
    checks = dict(checks or {})
    bad = set(checks) - set(VALID_CHECKS)
    if bad:
        raise ValueError(f"Unknown checks {sorted(bad)}; valid: {VALID_CHECKS}")
    for k, v in checks.items():
        if v is None or not np.isfinite(v):
            raise ValueError(
                f"Threshold for check {k!r} must be a finite number; got {v!r}."
            )

    x = y[int(start_index) :]
    m = int(x.size)
    diag: Dict[str, Any] = {"n_samples": m}

    if not np.all(np.isfinite(x)):
        diag.update(
            {
                k: math.nan
                for k in (
                    "slope",
                    "cusum",
                    "mean",
                    "variance",
                    "acf",
                    "huber",
                    "ess",
                    "tau_int",
                )
            }
        )
        failed = list(checks)  # nothing can be verified on non-finite data
        return ValidationResult(
            accepted=False if checks else None,
            diagnostics=diag,
            failed_checks=failed,
            checks=checks,
            start_index=int(start_index),
            n_suffix=m,
        )

    info = estimate_autocorrelation(x)
    diag["tau_int"] = info.tau_int if info.valid else math.nan
    diag["ess"] = info.ess if info.valid else math.nan
    diag["tau_valid"] = info.valid

    diag["slope"] = slope_stability(x, eps=eps)
    diag["cusum"] = cusum_stability(x, eps=eps)
    diag["huber"] = huber_suffix(x, delta=huber_delta, eps=eps)

    width: Optional[int]
    if block_width is None:
        width = None
    else:
        try:
            width, _ = resolve_block_width(x, block_width)
        except ValueError as exc:
            width = None
            diag["block_width_error"] = str(exc)
    diag["block_width"] = width
    if width is not None:
        diag["mean"] = block_mean_stability(x, width, eps=eps)
        diag["variance"] = block_variance_stability(x, width, eps=eps)
        diag["acf"] = (
            acf_stability(x, width, acf_lags, eps=eps)
            if acf_lags < width - 1
            else math.nan
        )
    else:
        diag["mean"] = diag["variance"] = diag["acf"] = math.nan

    if run_adf or "adf_pvalue" in checks:
        diag["adf_pvalue"] = _adf_pvalue(x) if m >= 8 else math.nan
    if run_kpss or "kpss_pvalue" in checks:
        diag["kpss_pvalue"] = _kpss_pvalue(x) if m >= 8 else math.nan

    failed: List[str] = []
    for name, thr in checks.items():
        if name == "min_samples":
            value = float(m)
        elif name == "min_ess":
            value = float(diag["ess"])
        else:
            value = float(diag.get(name, math.nan))
        if not np.isfinite(value):
            failed.append(name)  # an undefined diagnostic cannot pass a gate
            continue
        passed = value <= thr if name in LE_CHECKS else value >= thr
        if not passed:
            failed.append(name)

    accepted: Optional[bool] = None if not checks else (len(failed) == 0)
    return ValidationResult(
        accepted=accepted,
        diagnostics=diag,
        failed_checks=failed,
        checks=checks,
        start_index=int(start_index),
        n_suffix=m,
    )
