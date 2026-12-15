"""Steady-state suffix locator (Family B).

For every candidate start ``t`` the *suffix* ``S_t = y[t:]`` is scored by one
or more stability diagnostics; smaller means "more like a single stable
stochastic regime". The locator then applies a selection rule to the score
curve. This answers a different question from global segmentation: not
*where does the process change* but *after what point is the rest homogeneous*.

Diagnostics (all return a non-negative float; ``eps`` guards divisions):

* ``mean``     — block-mean stability ``SD(mu_b) / (SD(S_t) + eps)``
* ``slope``    — ``|beta_1| / (SD(S_t) + eps)`` with time rescaled to ``[0, 1]``
* ``variance`` — ``SD(log(s_b^2 + eps))`` across blocks
* ``acf``      — ``mean_l Var_b[rho_b(l)]``: variability of the block-wise
  autocorrelation *structure*; strong autocorrelation itself is not penalised
* ``cusum``    — ``max_k |S_k| / (s sqrt(n) + eps)``, ``S_k = cumsum(y - ybar)``
* ``huber``    — mean Huber loss of MAD-standardised residuals about the median

Composites are weighted sums of (optionally normalised) diagnostics. Named
presets are provided; arbitrary ``{name: weight}`` dicts are accepted.

**No default lower bound on candidates.** ``t = 0`` is a candidate unless the
caller supplies ``min_index``; the only implicit exclusion is the structural
one that a suffix must contain at least ``min_suffix_size`` samples (default:
two blocks), which is required for the block diagnostics to exist at all.

Relative normalisation (``"robust_05_95"``) rescales each diagnostic across the
candidate axis. It cannot establish that *any* suffix is steady — every curve
has a minimum — so use :mod:`.validation` for that.
"""

from __future__ import annotations

import math
import time as _time
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

from .autocorrelation import estimate_autocorrelation_tail, resolve_block_width
from .costs import huber_rho
from .results import (
    STATUS_CANDIDATE_ONLY,
    STATUS_INSUFFICIENT_DATA,
    AutocorrelationInfo,
    SteadyStateResult,
)

NORMALIZERS = ("none", "robust_05_95")
SELECTIONS = ("global_min", "earliest_near_optimal", "earliest_persistent")


# --------------------------------------------------------------------------- #
# single-suffix diagnostics
# --------------------------------------------------------------------------- #
def _blocks(x: np.ndarray, block_width: int) -> np.ndarray:
    """Non-overlapping blocks of ``x`` as a 2-D array ``(n_blocks, block_width)``."""
    nb = x.size // block_width
    if nb < 1:
        return x[:0].reshape(0, block_width)
    return x[: nb * block_width].reshape(nb, block_width)


def _sd(x: np.ndarray) -> float:
    return float(np.std(x, ddof=1)) if x.size > 1 else 0.0


def block_mean_stability(x, block_width: int, *, eps: float = 1e-12) -> float:
    """``SD(block means) / (SD(x) + eps)``; needs at least two blocks."""
    x = np.asarray(x, dtype=float)
    B = _blocks(x, block_width)
    if B.shape[0] < 2:
        return math.nan
    return _sd(B.mean(axis=1)) / (_sd(x) + eps)


def slope_stability(x, *, eps: float = 1e-12) -> float:
    """``|beta_1| / (SD(x) + eps)`` for ``y = beta_0 + beta_1 u``, ``u in [0, 1]``."""
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 3:
        return math.nan
    u = np.linspace(0.0, 1.0, n)
    uc = u - u.mean()
    beta1 = float(np.dot(uc, x - x.mean()) / np.dot(uc, uc))
    return abs(beta1) / (_sd(x) + eps)


def block_variance_stability(x, block_width: int, *, eps: float = 1e-12) -> float:
    """``SD(log(s_b^2 + eps))`` across blocks; needs at least two blocks of >= 2."""
    x = np.asarray(x, dtype=float)
    if block_width < 2:
        return math.nan
    B = _blocks(x, block_width)
    if B.shape[0] < 2:
        return math.nan
    v = np.log(np.var(B, axis=1, ddof=1) + eps)
    return _sd(v)


def _block_acf(B: np.ndarray, n_lags: int) -> np.ndarray:
    """Autocorrelation ``rho_b(l)`` for ``l = 1..n_lags`` of each row of ``B``."""
    Bc = B - B.mean(axis=1, keepdims=True)
    denom = np.sum(Bc * Bc, axis=1)
    out = np.empty((B.shape[0], n_lags))
    for lag in range(1, n_lags + 1):
        num = np.sum(Bc[:, :-lag] * Bc[:, lag:], axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, lag - 1] = np.where(denom > 0, num / denom, 0.0)
    return out


def acf_stability(x, block_width: int, n_lags: int, *, eps: float = 1e-12) -> float:
    """``(1/L) sum_l Var_b[rho_b(l)]``: variability of the ACF *shape* across blocks."""
    x = np.asarray(x, dtype=float)
    if n_lags < 1:
        raise ValueError("n_lags must be >= 1.")
    if block_width <= n_lags + 1:
        return math.nan
    B = _blocks(x, block_width)
    if B.shape[0] < 2:
        return math.nan
    R = _block_acf(B, n_lags)
    return float(np.mean(np.var(R, axis=0, ddof=1)))


def cusum_stability(x, *, eps: float = 1e-12) -> float:
    """``max_k |S_k| / (s sqrt(n) + eps)`` with ``S_k = cumsum(x - xbar)``.

    The ``s sqrt(n)`` normalisation is the Brownian-bridge scale, so a
    stationary suffix scores ``O(1)`` regardless of its length.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 2:
        return math.nan
    S = np.cumsum(x - x.mean())
    return float(np.max(np.abs(S))) / (_sd(x) * math.sqrt(n) + eps)


def huber_suffix(x, *, delta: float = 1.345, eps: float = 1e-12) -> float:
    """Mean Huber loss of ``(x - median) / (1.4826 MAD)``."""
    x = np.asarray(x, dtype=float)
    if x.size < 2:
        return math.nan
    m = float(np.median(x))
    s = 1.4826 * float(np.median(np.abs(x - m)))
    if s <= 0.0:
        s = _sd(x)
    r = (x - m) / (s + eps)
    return float(np.mean(huber_rho(r, delta)))


DIAGNOSTIC_NAMES = ("mean", "slope", "variance", "acf", "cusum", "huber")


def compute_suffix_diagnostics(
    x,
    *,
    block_width: int,
    acf_lags: int = 10,
    huber_delta: float = 1.345,
    eps: float = 1e-12,
    which: Sequence[str] = DIAGNOSTIC_NAMES,
) -> Dict[str, float]:
    """All requested diagnostics for one suffix ``x``."""
    x = np.asarray(x, dtype=float)
    out: Dict[str, float] = {}
    for name in which:
        if name == "mean":
            out[name] = block_mean_stability(x, block_width, eps=eps)
        elif name == "slope":
            out[name] = slope_stability(x, eps=eps)
        elif name == "variance":
            out[name] = block_variance_stability(x, block_width, eps=eps)
        elif name == "acf":
            out[name] = acf_stability(x, block_width, acf_lags, eps=eps)
        elif name == "cusum":
            out[name] = cusum_stability(x, eps=eps)
        elif name == "huber":
            out[name] = huber_suffix(x, delta=huber_delta, eps=eps)
        else:
            raise ValueError(f"Unknown diagnostic {name!r}; valid: {DIAGNOSTIC_NAMES}")
    return out


# --------------------------------------------------------------------------- #
# composites
# --------------------------------------------------------------------------- #
COMPOSITE_PRESETS: Dict[str, Dict[str, float]] = {
    # single diagnostics as objectives
    "mean": {"mean": 1.0},
    "slope": {"slope": 1.0},
    "variance": {"variance": 1.0},
    "acf": {"acf": 1.0},
    "cusum": {"cusum": 1.0},
    "huber": {"huber": 1.0},
    # documented composites
    "core3": {"mean": 1 / 3, "slope": 1 / 3, "variance": 1 / 3},
    "core4_acf": {"mean": 0.25, "slope": 0.25, "variance": 0.25, "acf": 0.25},
    "robust4": {"mean": 0.25, "slope": 0.25, "variance": 0.25, "huber": 0.25},
    "core4_huber": {
        "mean": 0.2,
        "slope": 0.2,
        "variance": 0.2,
        "acf": 0.2,
        "huber": 0.2,
    },
    "drift": {"slope": 0.40, "cusum": 0.35, "mean": 0.25},
    "extended": {
        "mean": 0.20,
        "slope": 0.20,
        "variance": 0.20,
        "acf": 0.15,
        "cusum": 0.15,
        "huber": 0.10,
    },
    "variance_acf": {"variance": 0.5, "acf": 0.5},
    "mean_acf": {"mean": 0.5, "acf": 0.5},
    "mean_variance_acf": {"mean": 1 / 3, "variance": 1 / 3, "acf": 1 / 3},
    "slope_variance_acf": {"slope": 1 / 3, "variance": 1 / 3, "acf": 1 / 3},
}
# Aliases resolve to ONE preset so there is a single implementation.
COMPOSITE_ALIASES: Dict[str, str] = {
    "core3_huber": "robust4",
    "core4": "core4_acf",
}


def resolve_objective(
    objective: Union[str, Dict[str, float]],
) -> Tuple[str, Dict[str, float]]:
    """Return ``(name, weights)`` for a preset name, alias, or explicit weight dict."""
    if isinstance(objective, dict):
        if not objective:
            raise ValueError("objective weights dict is empty.")
        bad = set(objective) - set(DIAGNOSTIC_NAMES)
        if bad:
            raise ValueError(
                f"Unknown diagnostics in weights: {sorted(bad)}; valid: {DIAGNOSTIC_NAMES}"
            )
        if any((not np.isfinite(w)) or w < 0 for w in objective.values()):
            raise ValueError("objective weights must be finite and non-negative.")
        if sum(objective.values()) <= 0:
            raise ValueError("objective weights must not all be zero.")
        return "custom", {k: float(v) for k, v in objective.items()}
    if not isinstance(objective, str):
        raise TypeError(
            "objective must be a preset name or a {diagnostic: weight} dict."
        )
    key = objective.lower()
    key = COMPOSITE_ALIASES.get(key, key)
    if key not in COMPOSITE_PRESETS:
        raise ValueError(
            f"Unknown objective {objective!r}. Presets: {sorted(COMPOSITE_PRESETS)}; "
            f"aliases: {COMPOSITE_ALIASES}"
        )
    return key, dict(COMPOSITE_PRESETS[key])


# --------------------------------------------------------------------------- #
# normalisation and selection
# --------------------------------------------------------------------------- #
def normalize_scores(
    values: np.ndarray, method: str, *, eps: float = 1e-12
) -> np.ndarray:
    """Normalise one diagnostic across candidates.

    ``"none"`` returns the input; ``"robust_05_95"`` maps the 5th–95th
    percentile range onto ``[0, 1]`` and clips. NaNs are preserved.
    """
    if method not in NORMALIZERS:
        raise ValueError(f"Unknown normalize {method!r}; valid: {NORMALIZERS}")
    v = np.asarray(values, dtype=float)
    if method == "none":
        return v
    finite = v[np.isfinite(v)]
    if finite.size == 0:
        return v
    q05, q95 = np.percentile(finite, [5, 95])
    out = (v - q05) / (q95 - q05 + eps)
    return np.clip(out, 0.0, 1.0)


def select_candidate(
    scores: np.ndarray,
    *,
    selection: str = "global_min",
    tolerance: Optional[float] = None,
    persistence: Optional[int] = None,
) -> Tuple[Optional[int], Dict[str, Any]]:
    """Pick a position in ``scores`` (NaN = inadmissible) by the given rule.

    Returns ``(position, info)`` where ``position`` indexes ``scores`` (or
    ``None`` if every score is NaN). ``tolerance`` and ``persistence`` are
    required by the rules that use them — there are no hidden defaults.
    """
    if selection not in SELECTIONS:
        raise ValueError(f"Unknown selection {selection!r}; valid: {SELECTIONS}")
    s = np.asarray(scores, dtype=float)
    ok = np.isfinite(s)
    if not ok.any():
        return None, {"rule": selection, "reason": "all candidates inadmissible"}
    c_min = float(np.nanmin(np.where(ok, s, np.nan)))
    argmin = int(np.nanargmin(np.where(ok, s, np.nan)))
    info: Dict[str, Any] = {"rule": selection, "score_min": c_min, "argmin": argmin}
    if selection == "global_min":
        return argmin, info
    if tolerance is None or tolerance < 0:
        raise ValueError(f"selection={selection!r} requires a non-negative tolerance.")
    thr = c_min + float(tolerance)
    below = ok & (s <= thr)
    info.update(tolerance=float(tolerance), threshold=thr)
    if selection == "earliest_near_optimal":
        return int(np.argmax(below)), info
    if persistence is None or int(persistence) < 1:
        raise ValueError("selection='earliest_persistent' requires persistence >= 1.")
    p = int(persistence)
    info["persistence"] = p
    run = 0
    for i, flag in enumerate(below):
        run = run + 1 if flag else 0
        if run >= p:
            return i - p + 1, info
    # No run long enough: fall back to the earliest near-optimal, and say so.
    info["note"] = (
        f"no run of {p} consecutive near-optimal candidates; used earliest near-optimal"
    )
    return int(np.argmax(below)), info


# --------------------------------------------------------------------------- #
# locator
# --------------------------------------------------------------------------- #
def suffix_objective_curve(
    y,
    *,
    weights: Dict[str, float],
    candidates: np.ndarray,
    block_width: Optional[int] = None,
    n_blocks: Optional[int] = None,
    acf_lags: int,
    huber_delta: float,
    eps: float,
    normalize: str,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray]:
    """Evaluate every weighted diagnostic on every candidate suffix.

    Exactly one of ``block_width`` (same width for all suffixes) or
    ``n_blocks`` (same number of blocks for all suffixes; width
    ``(n - t) // n_blocks``) must be given.

    Returns ``(objective, raw_components, normalized_components, widths)``,
    each indexed like ``candidates``.
    """
    if (block_width is None) == (n_blocks is None):
        raise ValueError("Give exactly one of block_width or n_blocks.")
    y = np.asarray(y, dtype=float)
    n = y.size
    names = [k for k, w in weights.items() if w > 0]
    raw = {k: np.full(candidates.size, math.nan) for k in names}
    widths = np.empty(candidates.size, dtype=int)
    for i, t in enumerate(candidates):
        m = n - int(t)
        w = int(block_width) if block_width is not None else max(1, m // int(n_blocks))
        widths[i] = w
        d = compute_suffix_diagnostics(
            y[int(t) :],
            block_width=w,
            acf_lags=acf_lags,
            huber_delta=huber_delta,
            eps=eps,
            which=names,
        )
        for k in names:
            raw[k][i] = d[k]
    normed = {k: normalize_scores(raw[k], normalize, eps=eps) for k in names}
    obj = np.zeros(candidates.size)
    for k in names:
        obj = obj + weights[k] * normed[k]
    obj[~np.all(np.isfinite(np.stack([normed[k] for k in names])), axis=0)] = math.nan
    return obj, raw, normed, widths


def detect_steady_state_suffix(
    y,
    *,
    time=None,
    objective: Union[str, Dict[str, float]] = "core4_acf",
    normalize: str = "none",
    selection: str = "global_min",
    tolerance: Optional[float] = None,
    persistence: Optional[int] = None,
    block_width: Union[int, str, None] = "auto",
    n_blocks: Optional[int] = None,
    acf_lags: int = 10,
    huber_delta: float = 1.345,
    eps: float = 1e-12,
    min_suffix_size: Optional[int] = None,
    min_index: int = 0,
    step: int = 1,
    candidate_indices: Optional[Sequence[int]] = None,
    tau_info: Optional[AutocorrelationInfo] = None,
) -> SteadyStateResult:
    """Locate the earliest suffix that behaves like one stable regime.

    Parameters
    ----------
    y : array-like
        1-D finite series.
    time : array-like, optional
        Time axis for reporting ``candidate_time``.
    objective : str or dict
        Preset name (see :data:`COMPOSITE_PRESETS`, aliases in
        :data:`COMPOSITE_ALIASES`) or ``{diagnostic: weight}``.
    normalize : {"none", "robust_05_95"}
        Per-diagnostic normalisation across candidates before weighting.
        Applied only when requested.
    selection : {"global_min", "earliest_near_optimal", "earliest_persistent"}
        Rule applied to the objective curve. The latter two require
        ``tolerance`` (absolute, in objective units); ``earliest_persistent``
        also requires ``persistence`` (consecutive candidates).
    block_width : int, "auto" or None
        *Fixed-width* blocking: the same width for every suffix. ``"auto"``
        uses ``round(tau_int)`` of the full series. Ignored when ``n_blocks``
        is given. ``"auto"`` estimates ``tau_int`` on the tail of the record
        (last half) unless ``tau_info`` is given. Under stationarity each block diagnostic is then flat in
        expectation but its sampling noise grows as the suffix shortens, so
        ``selection="global_min"`` is biased towards late candidates
        (winner's curse); prefer ``n_blocks`` or an ``earliest_*`` rule.
    n_blocks : int, optional
        *Fixed-count* blocking: every suffix is split into ``n_blocks`` blocks
        of width ``(n - t) // n_blocks``. All candidates then share one
        sampling distribution, and because block-statistic noise falls with
        block width the plateau is gently increasing in ``t`` with a genuine
        interior minimum at the transient end. Requires ``n_blocks >= 2``.
        The shortest scorable suffix is ``n_blocks`` times the largest of 2,
        ``acf_lags + 2`` (if ``acf`` is weighted) and ``ceil(tau_int)``.
    acf_lags : int
        Number of lags in the ACF-stability diagnostic. With ``block_width``
        it must be below ``block_width - 1``; with ``n_blocks`` the ACF term
        is NaN (inadmissible) for suffixes whose blocks are too short.
    huber_delta, eps :
        Huber threshold and division guard.
    min_suffix_size : int, optional
        Smallest admissible suffix. Defaults to ``2 * block_width`` — the
        structural minimum for two blocks — and is never a time floor.
    min_index : int
        **Explicit** lower bound on candidate starts. Default ``0``.
    step, candidate_indices :
        Candidate-grid thinning (mutually exclusive).
    tau_info : AutocorrelationInfo, optional
        Precomputed estimate for ``block_width="auto"``.

    Returns
    -------
    SteadyStateResult
        ``status`` is ``"candidate_only"`` (no validation is performed here)
        or ``"insufficient_data"``. The full objective curve and every
        component are in ``metadata``.
    """
    t0 = _time.perf_counter()
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("y must be a non-empty 1-D array.")
    if not np.all(np.isfinite(y)):
        raise ValueError("y contains NaN or inf; clean the series first.")
    n = int(y.size)
    tarr = None
    if time is not None:
        tarr = np.asarray(time, dtype=float)
        if tarr.shape != y.shape:
            raise ValueError("time must have the same length as y.")
    if n_blocks is None and block_width is None:
        raise ValueError(
            "Give block_width (int or 'auto') or n_blocks for the suffix locator."
        )
    if n_blocks is not None and int(n_blocks) < 2:
        raise ValueError("n_blocks must be >= 2.")
    if candidate_indices is not None and step != 1:
        raise ValueError("Use either candidate_indices or step > 1, not both.")
    if min_index < 0:
        raise ValueError("min_index must be >= 0.")

    name, weights = resolve_objective(objective)
    width: Optional[int] = None
    if n_blocks is not None:
        if tau_info is None:
            tau_info = estimate_autocorrelation_tail(y)
        blocking = {"mode": "n_blocks", "n_blocks": int(n_blocks)}
    else:
        width, auto_info = resolve_block_width(y, block_width, tau_info=tau_info)
        if tau_info is None:
            tau_info = auto_info
        blocking = {"mode": "block_width", "block_width": width}
    if (
        width is not None
        and "acf" in weights
        and weights["acf"] > 0
        and acf_lags >= width - 1
    ):
        raise ValueError(
            f"acf_lags={acf_lags} must be smaller than block_width-1={width - 1} "
            "for the ACF-stability diagnostic."
        )

    if min_suffix_size is not None:
        min_suffix = int(min_suffix_size)
    elif width is not None:
        min_suffix = 2 * width
    else:
        # Structural minimum for fixed-count blocking: every block needs >= 2
        # samples for the variance term and >= acf_lags + 2 for the ACF term.
        # A block shorter than one correlation time is not a meaningful block,
        # so tau_int (tail estimate) also sets a floor on the block length.
        per_block = 2
        if weights.get("acf", 0.0) > 0:
            per_block = max(per_block, int(acf_lags) + 2)
        if tau_info is not None and tau_info.valid:
            per_block = max(per_block, int(math.ceil(tau_info.tau_int)))
        min_suffix = per_block * int(n_blocks)
    if min_suffix < 2:
        raise ValueError("min_suffix_size must be >= 2.")
    last = n - min_suffix
    if last < min_index:
        return SteadyStateResult(
            status=STATUS_INSUFFICIENT_DATA,
            method="suffix",
            candidate_index=None,
            candidate_time=None,
            start_index=None,
            start_time=None,
            accepted=None,
            objective_value=None,
            n=n,
            autocorrelation=tau_info,
            metadata={
                "reason": f"n={n} allows no suffix of >= {min_suffix} samples starting at >= {min_index}",
                "objective": name,
                **blocking,
            },
        )
    if candidate_indices is None:
        cands = np.arange(int(min_index), last + 1, int(step), dtype=int)
    else:
        cands = np.unique(np.asarray(candidate_indices, dtype=int))
        cands = cands[(cands >= min_index) & (cands <= last)]
        if cands.size == 0:
            raise ValueError("No candidate_indices fall inside the admissible range.")

    obj, raw, normed, widths = suffix_objective_curve(
        y,
        weights=weights,
        candidates=cands,
        block_width=width,
        n_blocks=n_blocks,
        acf_lags=acf_lags,
        huber_delta=huber_delta,
        eps=eps,
        normalize=normalize,
    )
    pos, sel_info = select_candidate(
        obj, selection=selection, tolerance=tolerance, persistence=persistence
    )
    if pos is None:
        return SteadyStateResult(
            status=STATUS_INSUFFICIENT_DATA,
            method="suffix",
            candidate_index=None,
            candidate_time=None,
            start_index=None,
            start_time=None,
            accepted=None,
            objective_value=None,
            n=n,
            autocorrelation=tau_info,
            metadata={
                "reason": "every candidate produced a non-finite objective",
                "objective": name,
                **blocking,
                "selection": sel_info,
            },
        )
    t_star = int(cands[pos])
    diag = {k: float(raw[k][pos]) for k in raw}
    diag_norm = {f"{k}_normalized": float(normed[k][pos]) for k in normed}
    return SteadyStateResult(
        status=STATUS_CANDIDATE_ONLY,
        method="suffix",
        candidate_index=t_star,
        candidate_time=float(tarr[t_star]) if tarr is not None else None,
        start_index=t_star,
        start_time=float(tarr[t_star]) if tarr is not None else None,
        accepted=None,
        objective_value=float(obj[pos]),
        n=n,
        diagnostics={**diag, **diag_norm},
        autocorrelation=tau_info,
        metadata={
            "objective": name,
            "weights": weights,
            "normalize": normalize,
            "selection": sel_info,
            **blocking,
            "block_width_at_candidate": int(widths[pos]),
            "block_widths": widths,
            "acf_lags": acf_lags,
            "min_suffix_size": min_suffix,
            "min_index": int(min_index),
            "step": int(step),
            "candidates": cands,
            "objective_curve": obj,
            "components_raw": raw,
            "components_normalized": normed,
            "runtime_s": _time.perf_counter() - t0,
        },
    )
