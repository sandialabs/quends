"""Integrated autocorrelation time for the steady-state framework.

This is a thin, validated wrapper around the Geyer positive-pair estimator
already used throughout QUENDS (:func:`quends.base.utils._estimate_tau_int_from_series`),
so blocking, effective-sample-size penalties and MSER auto-batching all agree
with the rest of the library.

The wrapper adds what the raw helper does not: an explicit
:class:`~quends.steady_state.results.AutocorrelationInfo` result whose
``valid`` flag is ``False`` for inputs on which the estimate is meaningless
(constant, too short, non-finite). Callers must check ``valid``; nothing in
this package silently substitutes ``tau_int = 1`` for an invalid estimate.

**Transient bias.** Estimated on a whole record that still contains the
initial transient, ``tau_int`` is badly inflated: the slow deterministic
approach keeps neighbouring samples on the same side of the mean for hundreds
of lags, which the estimator reads as long memory. On an exponential decay
(time constant 80) over AR(1) noise the whole-record estimate was 39–51 against
a true 3–4.5 (about 10–14x); with a time constant of 250 it was 210 against
about 5. Every "auto" setting in this package therefore estimates ``tau_int``
on the **tail** of the record (:func:`estimate_autocorrelation_tail`, last half
by default), and :func:`quends.steady_state.detect_steady_state` refines it on
the detected steady segment. The window used is recorded in
``AutocorrelationInfo.window_start``.
"""

from __future__ import annotations

import math
import warnings
from typing import Optional

import numpy as np

from quends.base.utils import _estimate_tau_int_from_series

from .results import AutocorrelationInfo

METHOD_NAME = "geyer_positive_pair"

# Fewer samples than this cannot support an ACF estimate at all
# (``_estimate_tau_int_from_series`` returns 1.0 unconditionally below it).
_MIN_SAMPLES_FOR_ACF = 3

#: Fraction of the record (counted from the end) used for "auto" tau_int estimates.
DEFAULT_TAIL_FRACTION = 0.5


def tau_to_width(tau_int: float) -> int:
    """Block width implied by ``tau_int``: ``max(1, round(tau_int))``."""
    return int(max(1, round(float(tau_int))))


def _ensure_1d_float(y) -> np.ndarray:
    """Validate and coerce input to a finite 1-D float array."""
    arr = np.asarray(y, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"Expected a 1-D array, got shape {arr.shape}.")
    return arr


def estimate_autocorrelation(
    y, *, start: int = 0, min_samples: int = _MIN_SAMPLES_FOR_ACF
) -> AutocorrelationInfo:
    """Estimate the integrated autocorrelation time of ``y[start:]``.

    Parameters
    ----------
    y : array-like
        1-D series. NaN/inf entries make the estimate invalid rather than being
        dropped silently — clean the data first if that is what you want.
    start : int
        First index used. Pass the steady-state start to avoid the transient
        bias described in the module docstring. Recorded as ``window_start``.
    min_samples : int
        Fewer samples than this yields ``valid=False``.

    Returns
    -------
    AutocorrelationInfo
        ``tau_int`` in samples, ``ess = n / tau_int``, and a ``valid`` flag.
        When ``valid`` is ``False`` the numeric fields are still populated
        (``tau_int = 1``, ``ess = n``) so they can be logged, but they must not
        be used for inference.
    """
    arr = _ensure_1d_float(y)
    start = int(start)
    if not (0 <= start <= arr.size):
        raise ValueError(f"start={start} outside [0, {arr.size}].")
    arr = arr[start:]
    n = int(arr.size)
    max_lag = int(max(1, min(n // 4, 2000))) if n > 0 else 0

    def _invalid(reason: str) -> AutocorrelationInfo:
        return AutocorrelationInfo(
            tau_int=1.0,
            ess=float(n),
            n=n,
            max_lag=max_lag,
            method=METHOD_NAME,
            valid=False,
            reason=reason,
            window_start=start,
        )

    if n < min_samples:
        return _invalid(f"need at least {min_samples} samples, got {n}")
    if not np.all(np.isfinite(arr)):
        return _invalid("input contains NaN or inf")
    if np.ptp(arr) == 0.0:
        return _invalid("input is constant; autocorrelation is undefined")

    with warnings.catch_warnings(record=True) as caught:
        # The helper warns when tau_int is under-resolved relative to max_lag;
        # we surface that as a reason rather than a bare warning.
        warnings.simplefilter("always")
        tau = float(_estimate_tau_int_from_series(arr))

    if not np.isfinite(tau) or tau < 1.0:
        return _invalid(f"estimator returned non-finite or <1 tau_int ({tau})")

    info = AutocorrelationInfo(
        tau_int=tau,
        ess=float(n) / tau,
        n=n,
        max_lag=max_lag,
        method=METHOD_NAME,
        valid=True,
        reason=None,
        window_start=start,
    )
    if caught:
        # Still valid, but record that the ACF was truncated by max_lag.
        info.reason = (
            "tau_int is large relative to max_lag; estimate may be under-resolved"
        )
    return info


def estimate_autocorrelation_tail(
    y,
    *,
    tail_fraction: float = DEFAULT_TAIL_FRACTION,
    min_samples: int = _MIN_SAMPLES_FOR_ACF,
) -> AutocorrelationInfo:
    """Estimate ``tau_int`` on the last ``tail_fraction`` of the record.

    This is the starting estimate for every "auto" setting. It assumes only
    that the tail is closer to steady than the whole record; the assumption is
    checked afterwards by re-estimating on the detected steady segment (see
    :func:`quends.steady_state.detect_steady_state`).

    Parameters
    ----------
    y : array-like
        1-D series.
    tail_fraction : float
        In ``(0, 1]``. ``1`` uses the whole record (biased by any transient).
    min_samples : int
        Passed to :func:`estimate_autocorrelation`.
    """
    arr = _ensure_1d_float(y)
    if not (0.0 < float(tail_fraction) <= 1.0):
        raise ValueError(f"tail_fraction must be in (0, 1]; got {tail_fraction!r}.")
    start = int(math.floor(arr.size * (1.0 - float(tail_fraction))))
    return estimate_autocorrelation(arr, start=start, min_samples=min_samples)


def resolve_block_width(
    y,
    block_width,
    *,
    name: str = "block_width",
    tau_info: Optional[AutocorrelationInfo] = None,
    tail_fraction: float = DEFAULT_TAIL_FRACTION,
) -> tuple:
    """Turn a ``block_width`` argument into an integer width.

    Parameters
    ----------
    y : array-like
        The series the width will be applied to.
    block_width : int, ``"auto"`` or ``None``
        ``"auto"`` uses ``round(tau_int)``; an ``int`` is used as given;
        ``None`` means "no blocking" and returns ``(1, None)``.
    name : str
        Argument name for error messages.
    tau_info : AutocorrelationInfo, optional
        Estimate to use for ``"auto"``. When omitted it is estimated on the
        tail of ``y`` (:func:`estimate_autocorrelation_tail`), never on the
        whole record.
    tail_fraction : float
        Tail used when ``tau_info`` is omitted.

    Returns
    -------
    (width, info)
        ``width`` is a positive ``int``; ``info`` is the
        :class:`AutocorrelationInfo` used (or ``None`` when not needed).

    Raises
    ------
    ValueError
        If ``"auto"`` is requested but ``tau_int`` is invalid, or the resolved
        width is larger than the record.
    """
    arr = _ensure_1d_float(y)
    n = arr.size
    if block_width is None:
        return 1, None
    if isinstance(block_width, str):
        if block_width != "auto":
            raise ValueError(
                f"{name} must be an int, 'auto' or None; got {block_width!r}."
            )
        info = (
            tau_info
            if tau_info is not None
            else estimate_autocorrelation_tail(arr, tail_fraction=tail_fraction)
        )
        if not info.valid:
            raise ValueError(
                f"{name}='auto' requested but tau_int could not be estimated: {info.reason}."
            )
        width = tau_to_width(info.tau_int)
    else:
        if isinstance(block_width, bool) or int(block_width) != block_width:
            raise ValueError(
                f"{name} must be an int, 'auto' or None; got {block_width!r}."
            )
        width = int(block_width)
        info = None
        if width < 1:
            raise ValueError(f"{name} must be >= 1; got {width}.")
    if width > n:
        raise ValueError(f"{name}={width} exceeds the record length n={n}.")
    return width, info
