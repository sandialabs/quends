"""MSER — Marginal Standard Error Rule (initial-transient deletion baseline).

For a truncation point ``d`` (number of leading samples discarded),

.. math::

    \\mathrm{MSER}(d) = \\frac{\\sum_{t=d}^{n-1} (y_t - \\bar y_{d:n})^2}{(n - d)^2},
    \\qquad d^* = \\arg\\min_d \\mathrm{MSER}(d).

The numerator is the retained-sample SSE and the extra ``1/(n-d)`` makes the
statistic an estimate of the *squared standard error* of the retained mean, so
the rule trades bias (keeping transient) against variance (discarding data).

Following the method's standard definition, the minimisation is restricted to
``d <= max_fraction * n`` (default one half). This guards against the
degenerate minimum at the end of the record; it is part of the estimator, not
an arbitrary start-time floor, and it is configurable.

Batched form (``batch_size > 1``) applies the rule to non-overlapping batch
means and maps ``d^*`` back to original samples (``d_batch * batch_size``).
``batch_size="auto"`` uses ``round(tau_int)`` estimated on the tail of the record.
"""

from __future__ import annotations

import math
import time as _time
from typing import Any, Dict, Optional, Union

import numpy as np

from quends.base.utils import _compute_block_means

from .autocorrelation import resolve_block_width
from .results import (
    STATUS_CANDIDATE_ONLY,
    STATUS_INSUFFICIENT_DATA,
    AutocorrelationInfo,
    SteadyStateResult,
)


def mser_curve(y, *, max_fraction: float = 0.5) -> np.ndarray:
    """``MSER(d)`` for ``d = 0 .. floor(max_fraction * n)`` (inclusive), via prefix sums.

    Entries beyond the admissible range are not returned. Needs at least two
    retained samples, so ``d <= n - 2`` is also enforced.
    """
    y = np.asarray(y, dtype=float)
    n = y.size
    if n < 2:
        return np.array([], dtype=float)
    if not (0.0 < max_fraction <= 1.0):
        raise ValueError("max_fraction must be in (0, 1].")
    d_max = min(int(math.floor(max_fraction * n)), n - 2)
    if d_max < 0:
        return np.array([], dtype=float)
    yc = y - y.mean()
    s1 = np.concatenate([[0.0], np.cumsum(yc)])
    s2 = np.concatenate([[0.0], np.cumsum(yc * yc)])
    d = np.arange(0, d_max + 1)
    m = n - d
    tail_s1 = s1[n] - s1[d]
    tail_s2 = s2[n] - s2[d]
    sse = np.maximum(tail_s2 - tail_s1 * tail_s1 / m, 0.0)
    return sse / (m.astype(float) ** 2)


def mser(
    y,
    *,
    time=None,
    batch_size: Union[int, str] = 1,
    max_fraction: float = 0.5,
    min_index: int = 0,
    tau_info: Optional[AutocorrelationInfo] = None,
) -> SteadyStateResult:
    """Locate the MSER truncation point.

    Parameters
    ----------
    y : array-like
        1-D finite series.
    time : array-like, optional
        Time axis for ``candidate_time``.
    batch_size : int or "auto"
        ``1`` applies MSER to raw samples; ``k > 1`` to non-overlapping batch
        means of width ``k``; ``"auto"`` uses ``round(tau_int)``.
    max_fraction : float
        Upper limit of the search, as a fraction of the (batched) record.
    min_index : int
        **Explicit** lower bound on ``d`` in original samples. Default ``0``.
    tau_info : AutocorrelationInfo, optional
        Precomputed estimate for ``batch_size="auto"``.

    Returns
    -------
    SteadyStateResult
        ``status == "candidate_only"``; the curve is in ``metadata["mser_curve"]``.
    """
    t0 = _time.perf_counter()
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("y must be a non-empty 1-D array.")
    if not np.all(np.isfinite(y)):
        raise ValueError("y contains NaN or inf; clean the series first.")
    if min_index < 0:
        raise ValueError("min_index must be >= 0.")
    n = int(y.size)
    tarr = None
    if time is not None:
        tarr = np.asarray(time, dtype=float)
        if tarr.shape != y.shape:
            raise ValueError("time must have the same length as y.")

    width, auto_info = resolve_block_width(
        y, batch_size, name="batch_size", tau_info=tau_info
    )
    if tau_info is None:
        tau_info = auto_info

    yb = _compute_block_means(y, width, method="non-overlapping") if width > 1 else y
    curve = mser_curve(yb, max_fraction=max_fraction)
    d_min = int(math.ceil(min_index / width))
    meta: Dict[str, Any] = {
        "batch_size": width,
        "n_batches": int(yb.size),
        "max_fraction": max_fraction,
        "min_index": int(min_index),
        "mser_curve": curve,
        "runtime_s": None,
    }
    if curve.size == 0 or d_min >= curve.size:
        meta["reason"] = (
            f"no admissible truncation point: n_batches={yb.size}, "
            f"max_fraction={max_fraction}, min_index={min_index}"
        )
        meta["runtime_s"] = _time.perf_counter() - t0
        return SteadyStateResult(
            status=STATUS_INSUFFICIENT_DATA,
            method="mser",
            candidate_index=None,
            candidate_time=None,
            start_index=None,
            start_time=None,
            accepted=None,
            objective_value=None,
            n=n,
            autocorrelation=tau_info,
            metadata=meta,
        )
    d_b = d_min + int(np.argmin(curve[d_min:]))
    d_star = int(d_b * width)
    meta["d_batch"] = int(d_b)
    meta["runtime_s"] = _time.perf_counter() - t0
    return SteadyStateResult(
        status=STATUS_CANDIDATE_ONLY,
        method="mser",
        candidate_index=d_star,
        candidate_time=float(tarr[d_star]) if tarr is not None else None,
        start_index=d_star,
        start_time=float(tarr[d_star]) if tarr is not None else None,
        accepted=None,
        objective_value=float(curve[d_b]),
        n=n,
        diagnostics={
            "mser": float(curve[d_b]),
            "mser_min_over_curve": float(curve.min()),
        },
        autocorrelation=tau_info,
        metadata=meta,
    )
