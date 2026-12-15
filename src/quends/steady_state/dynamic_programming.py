"""Exact optimal segmentation by dynamic programming (Family A).

Given a segment cost ``C(a, b)`` on half-open segments ``[a, b)``, define
``D(k, t)`` as the minimum cost of splitting ``y[0:t]`` into exactly ``k``
segments:

.. math::

    D(1, t) = C(0, t), \\qquad
    D(k, t) = \\min_{s} \\big[ D(k-1, s) + C(s, t) \\big],

subject to every segment being at least ``min_segment_size`` long. The
minimising ``s`` is stored in ``P(k, t)`` and a traceback from ``P(K, n)``
recovers the ``K - 1`` breakpoints. The full table for ``k = 1..K_max`` is
built in one pass, so searching over ``K`` costs nothing extra.

Model selection adds a penalty that grows with ``K``; see :func:`penalty_value`.
The penalty is defined on the ``-2 log L`` scale and is rescaled by
:meth:`SegmentCost.noise_variance` for sum-of-squares costs — explicitly, never
silently.

Complexity is ``O(K_max * n * |candidates|)`` with O(1) vectorised costs
(prefix-sum costs) and ``O(K_max * n^2 * f)`` for costs that must refit each
segment (``ARCost``, ``HuberCost``), where ``f`` is the per-fit cost. Use
``step`` or ``candidate_indices`` to thin the breakpoint grid for long records.
PELT-style pruning is deliberately not implemented here; correctness first.

**There is no default lower bound on breakpoint positions.** The first
observation is eligible as a segment start unless the caller passes
``min_index``.
"""

from __future__ import annotations

import math
import time as _time
import warnings
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from quends.base.utils import _compute_block_means

from .autocorrelation import estimate_autocorrelation_tail, resolve_block_width
from .costs import SegmentCost, build_segment_cost, noise_variance_lag
from .results import STATUS_NO_ADMISSIBLE, AutocorrelationInfo, SegmentationResult

#: ``min_segment_size="auto"`` = ceil(AUTO_MIN_SEGMENT_TAUS * tau_int) samples:
#: a regime shorter than a few correlation times cannot be told apart from a
#: noise excursion. Opt-in only; the default minimum is the cost's own.
AUTO_MIN_SEGMENT_TAUS = 10

PENALTIES = ("none", "bic", "bic_effective", "bic_tau", "mdl")


# --------------------------------------------------------------------------- #
# penalties
# --------------------------------------------------------------------------- #
def penalty_value(
    penalty: str,
    n_segments: int,
    n: int,
    n_params: int,
    *,
    n_eff: Optional[float] = None,
    tau_int: Optional[float] = None,
    cost_scale: str = "neg2loglik",
    noise_variance: float = 1.0,
) -> float:
    """Model-selection penalty for a segmentation into ``n_segments`` pieces.

    Parameters
    ----------
    penalty : {"none", "bic", "bic_effective", "bic_tau", "mdl"}
        ``"bic"``: ``K * d * log(n)``.
        ``"bic_effective"``: ``K * d * log(n_eff)`` — requires ``n_eff``.
        Note ``log(n_eff) < log(n)``, so this *lowers* the penalty and cannot
        prevent over-segmentation of autocorrelated noise.
        ``"bic_tau"``: ``tau_int * K * d * log(n_eff)`` with
        ``n_eff = n / tau_int`` — requires ``tau_int``.
        The fit cost is ``-2 log L`` computed as if the samples were
        independent, so with autocorrelation it overstates the evidence by
        about ``tau_int``. Comparing models on the effective scale means
        ``fit_cost / tau_int + K * d * log(n_eff)``; multiplying through by
        ``tau_int`` to keep the fit cost in its own units gives the form above.
        Both factors matter: scaling by ``tau_int`` without also replacing
        ``n`` by ``n_eff`` over-penalises badly at low effective sample size
        (at ``tau_int = 100``, ``n = 1014`` it is 3x too strong, forcing
        ``K = 1``). Needs ``n_eff > 1``. Not for costs that model serial
        dependence themselves (``ar``, ``trend_ar``).
        ``"mdl"``: ``K * d * log(n) + (K - 1) * log(n)`` — BIC plus the cost of
        encoding each breakpoint location.
    n_segments : int
        ``K``.
    n : int
        Number of observations segmented.
    n_params : int
        Free parameters per segment, ``d``.
    n_eff : float, optional
        Effective sample size for ``"bic_effective"``. Must be supplied by the
        caller; it is never estimated here.
    tau_int : float, optional
        Integrated autocorrelation time (>= 1) for ``"bic_tau"``. Must be
        supplied by the caller.
    cost_scale : {"neg2loglik", "sse"}
        Scale of the cost the penalty will be added to.
    noise_variance : float
        For ``cost_scale="sse"`` the ``-2 log L`` penalty is multiplied by this
        variance so both terms are in squared-residual units.

    Returns
    -------
    float
    """
    if penalty not in PENALTIES:
        raise ValueError(f"Unknown penalty {penalty!r}. Valid choices: {PENALTIES}")
    if penalty == "none":
        return 0.0
    K, d = int(n_segments), int(n_params)
    if penalty == "bic":
        base = K * d * math.log(n)
    elif penalty == "bic_effective":
        if n_eff is None or not np.isfinite(n_eff) or n_eff <= 0:
            raise ValueError(
                "penalty='bic_effective' requires a valid n_eff (effective sample "
                "size); none was supplied. Pass tau_info or use penalty='bic'."
            )
        base = K * d * math.log(float(n_eff))
    elif penalty == "bic_tau":
        if tau_int is None or not np.isfinite(tau_int) or tau_int < 1.0:
            raise ValueError(
                "penalty='bic_tau' requires a valid tau_int (>= 1); none was supplied. "
                "Pass tau_info or use penalty='bic'."
            )
        n_eff = float(n) / float(tau_int)
        if n_eff <= 1.0:
            raise ValueError(
                f"penalty='bic_tau' needs n_eff = n / tau_int > 1, but n={n} and "
                f"tau_int={tau_int:.3g} give n_eff={n_eff:.3g}: the record holds no "
                "usable independent information at that correlation time."
            )
        base = float(tau_int) * K * d * math.log(n_eff)
    else:  # mdl
        base = K * d * math.log(n) + (K - 1) * math.log(n)
    if cost_scale == "sse":
        return float(base * noise_variance)
    if cost_scale != "neg2loglik":
        raise ValueError(f"Unknown cost_scale {cost_scale!r}.")
    return float(base)


# --------------------------------------------------------------------------- #
# core DP
# --------------------------------------------------------------------------- #
def _resolve_candidates(
    n: int,
    candidate_indices: Optional[Sequence[int]],
    step: int,
    min_index: int,
) -> np.ndarray:
    """Sorted array of admissible segment-boundary positions in ``[0, n]``.

    Position ``0`` and ``n`` are always included. Interior boundaries are
    restricted to ``>= min_index`` (an explicit, user-supplied lower bound —
    the default ``0`` imposes nothing).
    """
    if step < 1 or int(step) != step:
        raise ValueError(f"step must be a positive integer; got {step!r}.")
    if min_index < 0 or min_index > n:
        raise ValueError(f"min_index must be in [0, {n}]; got {min_index}.")
    if candidate_indices is None:
        interior = np.arange(0, n + 1, int(step))
    else:
        interior = np.unique(np.asarray(candidate_indices, dtype=int))
        if interior.size and (interior.min() < 0 or interior.max() > n):
            raise ValueError(f"candidate_indices must lie in [0, {n}].")
    interior = interior[interior >= min_index]
    cands = np.unique(np.concatenate([[0], interior, [n]]).astype(int))
    return cands


def _dp_tables(
    cost: SegmentCost,
    n: int,
    k_max: int,
    min_size: int,
    cands: np.ndarray,
) -> tuple:
    """Fill ``D[k, t]`` and predecessor ``P[k, t]`` for ``k = 1..k_max``.

    Only positions in ``cands`` are used as segment ends ``t`` and starts
    ``s``; other entries stay ``inf`` / ``-1``.
    """
    D = np.full((k_max + 1, n + 1), math.inf, dtype=float)
    P = np.full((k_max + 1, n + 1), -1, dtype=int)
    cand_set = cands
    # k = 1: a single segment from 0.
    for t in cand_set:
        if t >= min_size:
            D[1, t] = cost.cost(0, int(t))
            P[1, t] = 0
    for k in range(2, k_max + 1):
        prev = D[k - 1]
        for t in cand_set:
            if t < k * min_size:
                continue
            # admissible starts s: s in cands, s <= t - min_size, D[k-1, s] finite
            mask = (cand_set <= t - min_size) & np.isfinite(prev[cand_set])
            if not mask.any():
                continue
            starts = cand_set[mask]
            vals = prev[starts] + cost.cost_batch(starts, int(t))
            i = int(np.argmin(vals))
            if np.isfinite(vals[i]):
                D[k, t] = vals[i]
                P[k, t] = int(starts[i])
    return D, P


def _traceback(P: np.ndarray, k: int, n: int) -> List[int]:
    """Recover the ``k - 1`` breakpoints ending at ``n`` from the predecessor table."""
    bps: List[int] = []
    t = n
    for kk in range(k, 1, -1):
        s = int(P[kk, t])
        if s < 0:
            raise RuntimeError("Traceback hit an unreachable state; this is a bug.")
        bps.append(s)
        t = s
    bps.reverse()
    return bps


def _segment_costs(cost: SegmentCost, bps: List[int], n: int) -> List[float]:
    edges = [0] + bps + [n]
    return [cost.cost(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


# --------------------------------------------------------------------------- #
# public entry point
# --------------------------------------------------------------------------- #
def segment_dynamic_programming(
    y,
    cost="gaussian",
    *,
    time=None,
    n_segments: Optional[int] = None,
    max_segments: int = 5,
    penalty: str = "none",
    min_segment_size: Union[int, str, None] = None,
    candidate_indices: Optional[Sequence[int]] = None,
    step: int = 1,
    block_width=None,
    tau_info: Optional[AutocorrelationInfo] = None,
    min_index: int = 0,
    **cost_kwargs: Any,
) -> SegmentationResult:
    """Globally optimal segmentation of a series by exact dynamic programming.

    Parameters
    ----------
    y : array-like
        1-D series (finite values).
    cost : str or SegmentCost
        Segment-cost model; see :func:`~quends.steady_state.costs.build_segment_cost`.
    time : array-like, optional
        Time axis, same length as ``y``. Used by trend costs and to report
        ``breakpoint_times``.
    n_segments : int, optional
        Fixed ``K``. If ``None``, ``K`` is searched over ``1..max_segments``
        using ``penalty``.
    max_segments : int
        Upper bound of the ``K`` search (ignored when ``n_segments`` is given).
    penalty : {"none", "bic", "bic_effective", "mdl"}
        Model-selection penalty for the ``K`` search. With ``"none"`` and no
        fixed ``K``, the largest feasible ``K`` always wins — usually not what
        you want.
    min_segment_size : int, optional
        Minimum segment length **in original samples**. Defaults to the cost's
        ``min_size``. When blocking is used this is converted to blocks
        (rounded up) and the cost's own ``min_size`` still applies in
        block units.
    candidate_indices : sequence of int, optional
        Restrict breakpoint positions to these indices (in original samples,
        before blocking). Mutually exclusive with ``step > 1``.
    step : int
        Consider every ``step``-th index as a breakpoint candidate (grid
        thinning). ``1`` = exact.
    block_width : int, "auto" or None
        Average the series into non-overlapping blocks of this width before
        segmenting. ``"auto"`` uses ``round(tau_int)``. Breakpoints are mapped
        back to original indices (``block_index * width``) and times.
    tau_info : AutocorrelationInfo, optional
        Precomputed autocorrelation estimate (for ``"bic_effective"``,
        ``block_width="auto"`` and ``min_segment_size="auto"``). When needed and
        absent it is estimated on the **tail** of ``y`` (last half), because a
        whole-record estimate is inflated by the transient.
    min_index : int
        **Explicit, user-supplied** lower bound on breakpoint positions (in
        original samples). Defaults to ``0`` — the whole record is eligible.
    **cost_kwargs :
        Forwarded to the cost constructor when ``cost`` is a name.

    Returns
    -------
    SegmentationResult
        ``status == "no_admissible_segmentation"`` (with empty breakpoints and
        ``total_cost == inf``) when no ``K`` in the search range is feasible
        under the size constraints — never a bogus breakpoint.

    Raises
    ------
    ValueError
        For invalid inputs and for incompatible option combinations that would
        double-correct for autocorrelation (``block_width`` with
        ``penalty="bic_effective"``).
    """
    t_start = _time.perf_counter()
    y_raw = np.asarray(y, dtype=float)
    if y_raw.ndim != 1:
        raise ValueError(f"y must be 1-D; got shape {y_raw.shape}.")
    n_raw = int(y_raw.size)
    if n_raw == 0:
        raise ValueError("y is empty.")
    if not np.all(np.isfinite(y_raw)):
        raise ValueError("y contains NaN or inf; clean the series before segmentation.")
    t_raw = None
    if time is not None:
        t_raw = np.asarray(time, dtype=float)
        if t_raw.shape != y_raw.shape:
            raise ValueError("time must have the same length as y.")
        if np.any(np.diff(t_raw) < 0):
            raise ValueError("time must be non-decreasing.")
    if candidate_indices is not None and step != 1:
        raise ValueError("Use either candidate_indices or step > 1, not both.")
    if n_segments is not None and (
        int(n_segments) < 1 or int(n_segments) != n_segments
    ):
        raise ValueError(f"n_segments must be a positive integer; got {n_segments!r}.")
    if int(max_segments) < 1:
        raise ValueError("max_segments must be >= 1.")

    cost_obj = build_segment_cost(cost, **cost_kwargs)

    # ---- autocorrelation handling ---------------------------------------
    width, auto_info = resolve_block_width(y_raw, block_width, tau_info=tau_info)
    if tau_info is None:
        tau_info = auto_info
    min_segment_requested = min_segment_size
    if isinstance(min_segment_size, str):
        if min_segment_size != "auto":
            raise ValueError(
                f"min_segment_size must be an int, 'auto' or None; got {min_segment_size!r}."
            )
        if tau_info is None:
            tau_info = estimate_autocorrelation_tail(y_raw)
        if not tau_info.valid:
            raise ValueError(
                f"min_segment_size='auto' needs a valid tau_int: {tau_info.reason}."
            )
        min_segment_size = int(math.ceil(AUTO_MIN_SEGMENT_TAUS * tau_info.tau_int))
    if width > 1 and penalty in ("bic_effective", "bic_tau"):
        raise ValueError(
            f"block_width and penalty={penalty!r} both correct for autocorrelation; "
            "using them together double-counts it. Choose one."
        )
    if penalty == "bic_tau" and cost_obj.handles_autocorrelation:
        raise ValueError(
            f"penalty='bic_tau' corrects for serial dependence, but the "
            f"{cost_obj.name!r} cost already models it; use penalty='bic' with this cost."
        )
    if width > 1 and cost_obj.handles_autocorrelation:
        warnings.warn(
            f"{cost_obj.__class__.__name__} already models serial dependence; "
            "block-averaging as well applies two corrections for the same effect. "
            "Proceeding because block_width was given explicitly.",
            stacklevel=2,
        )
    if width > 1:
        y_work = _compute_block_means(y_raw, width, method="non-overlapping")
        n = int(y_work.size)
        t_work = t_raw[: n * width : width] if t_raw is not None else None
        to_orig = lambda b: int(b) * width  # noqa: E731
    else:
        y_work, n, t_work = y_raw, n_raw, t_raw
        to_orig = int

    if penalty == "bic_effective":
        if tau_info is None:
            tau_info = estimate_autocorrelation_tail(y_raw)
        if not tau_info.valid:
            raise ValueError(
                f"penalty='bic_effective' needs a valid tau_int but estimation failed: "
                f"{tau_info.reason}. Use penalty='bic' or pass tau_info."
            )
        # n_eff of the *whole* record at the estimated decorrelation time
        # (tau_info.ess refers to the estimation window, not to n_raw).
        n_eff: Optional[float] = n_raw / float(tau_info.tau_int)
    else:
        n_eff = None
    tau_pen: Optional[float] = None
    if penalty == "bic_tau":
        if tau_info is None:
            tau_info = estimate_autocorrelation_tail(y_raw)
        if not tau_info.valid:
            raise ValueError(
                f"penalty='bic_tau' needs a valid tau_int but estimation failed: "
                f"{tau_info.reason}. Use penalty='bic' or pass tau_info."
            )
        tau_pen = float(tau_info.tau_int)

    # ---- size constraints (converted to the working resolution) ----------
    if min_segment_size is None:
        min_size = int(cost_obj.min_size)
    else:
        if int(min_segment_size) < 1:
            raise ValueError("min_segment_size must be >= 1.")
        min_size = max(int(cost_obj.min_size), int(math.ceil(min_segment_size / width)))
    if min_index < 0:
        raise ValueError("min_index must be >= 0.")
    min_index_work = int(math.ceil(min_index / width))
    cand_orig = None
    if candidate_indices is not None:
        cand_orig = np.asarray(candidate_indices, dtype=int)
        cand_work = np.unique(cand_orig // width)
    else:
        cand_work = None

    cost_obj.fit(y_work, t_work)
    cands = _resolve_candidates(n, cand_work, step, min_index_work)

    k_fixed = int(n_segments) if n_segments is not None else None
    k_max = k_fixed if k_fixed is not None else int(max_segments)
    if k_max * min_size > n:
        # Not even the largest K is feasible -> some K may still be; the table
        # handles it, but if even K=1 is infeasible we can stop here.
        pass
    if min_size > n:
        return _infeasible(
            cost_obj,
            penalty,
            n,
            t_start,
            width,
            n_raw,
            reason=(
                f"min_segment_size={min_size} (in {'blocks' if width > 1 else 'samples'}) "
                f"exceeds n={n}."
            ),
        )

    D, P = _dp_tables(cost_obj, n, k_max, min_size, cands)

    # ---- choose K ---------------------------------------------------------
    scale = cost_obj.cost_scale
    nv = cost_obj.noise_variance() if scale == "sse" and penalty != "none" else 1.0
    table: Dict[int, Dict[str, float]] = {}
    ks = [k_fixed] if k_fixed is not None else list(range(1, k_max + 1))
    best_k, best_total = None, math.inf
    for k in ks:
        fit_cost = float(D[k, n])
        if not np.isfinite(fit_cost):
            table[k] = {"fit_cost": math.inf, "penalty": math.nan, "total": math.inf}
            continue
        pen = penalty_value(
            penalty,
            k,
            n,
            cost_obj.n_params,
            n_eff=n_eff,
            tau_int=tau_pen,
            cost_scale=scale,
            noise_variance=nv,
        )
        total = fit_cost + pen
        table[k] = {"fit_cost": fit_cost, "penalty": pen, "total": total}
        if total < best_total:
            best_k, best_total = k, total
    if best_k is None:
        return _infeasible(
            cost_obj,
            penalty,
            n,
            t_start,
            width,
            n_raw,
            reason=(
                f"no segmentation with K in {ks} satisfies min_segment_size={min_size} "
                f"(n={n}); table={table}"
            ),
            table=table,
        )

    bps_work = _traceback(P, best_k, n)
    seg_costs = _segment_costs(cost_obj, bps_work, n)
    bps_orig = [to_orig(b) for b in bps_work]
    bp_times = [float(t_raw[b]) for b in bps_orig] if t_raw is not None else None

    meta: Dict[str, Any] = {
        "k_search": table,
        "n_original": n_raw,
        "block_width": width,
        "n_blocks": n if width > 1 else None,
        "breakpoints_block_space": bps_work if width > 1 else None,
        "min_segment_size_used": min_size,
        "min_index": int(min_index),
        "step": int(step),
        "n_candidates": int(cands.size),
        "cost_parameters": cost_obj.parameters,
        "cost_scale": scale,
        "noise_variance_for_penalty": nv if scale == "sse" else None,
        "noise_variance_lag": (
            noise_variance_lag(y_work) if scale == "sse" and penalty != "none" else None
        ),
        "n_eff": n_eff,
        "penalty_tau_int": tau_pen,
        "penalty_n_eff": (n_raw / tau_pen) if tau_pen else None,
        "tau_int": tau_info.tau_int if tau_info is not None else None,
        "tau_window_start": tau_info.window_start if tau_info is not None else None,
        "min_segment_size_requested": min_segment_requested,
        "min_segment_size_samples": min_segment_size,
        "runtime_s": _time.perf_counter() - t_start,
    }
    return SegmentationResult(
        breakpoints=bps_orig,
        breakpoint_times=bp_times,
        total_cost=float(best_total),
        segment_costs=seg_costs,
        n_segments=int(best_k),
        cost_name=cost_obj.name,
        penalty_name=penalty,
        penalty_value=float(table[best_k]["penalty"]),
        n=n_raw,
        status="ok",
        metadata=meta,
    )


def _infeasible(cost_obj, penalty, n, t_start, width, n_raw, *, reason, table=None):
    return SegmentationResult(
        breakpoints=[],
        breakpoint_times=None,
        total_cost=math.inf,
        segment_costs=[],
        n_segments=0,
        cost_name=cost_obj.name,
        penalty_name=penalty,
        penalty_value=math.nan,
        n=n_raw,
        status=STATUS_NO_ADMISSIBLE,
        metadata={
            "reason": reason,
            "k_search": table or {},
            "block_width": width,
            "n_blocks": n if width > 1 else None,
            "runtime_s": _time.perf_counter() - t_start,
        },
    )
