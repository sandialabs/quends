"""Public entry points for steady-state detection and result serialization.

* :func:`detect_steady_state` — one call, one method, optional validation.
* :func:`locate_and_validate` — locator + validation, with an explicit,
  opt-in search over alternative candidates when the first is rejected.
* :func:`result_to_dict` / :func:`result_to_json` / :func:`results_to_dataframe`
  — serialization at the result layer (no NumPy types leak out).

All methods share the convention that the first observation is an admissible
steady-state start unless the caller passes ``min_index``.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .autocorrelation import (
    DEFAULT_TAIL_FRACTION,
    estimate_autocorrelation,
    estimate_autocorrelation_tail,
    tau_to_width,
)
from .dynamic_programming import segment_dynamic_programming
from .mser import mser
from .results import (
    STATUS_ACCEPTED,
    STATUS_CANDIDATE_ONLY,
    STATUS_REJECTED,
    SegmentationResult,
    SteadyStateResult,
    ValidationResult,
)
from .suffix import detect_steady_state_suffix
from .terminal import detect_terminal_segment_dp
from .validation import validate_steady_state

METHODS = ("suffix", "dp", "terminal_dp", "mser")
#: Default maximum number of detection runs in the tau_int refinement loop.
TAU_MAX_ITER = 5

METHOD_ALIASES = {
    "segmentation": "dp",
    "dynamic_programming": "dp",
    "terminal": "terminal_dp",
}


def _as_time(y: np.ndarray, time) -> Optional[np.ndarray]:
    if time is None:
        return None
    tarr = np.asarray(time, dtype=float)
    if tarr.shape != y.shape:
        raise ValueError("time must have the same length as y.")
    return tarr


def _from_segmentation(
    seg: SegmentationResult, tarr: Optional[np.ndarray]
) -> SteadyStateResult:
    """Wrap a global segmentation as a steady-state candidate (last segment start)."""
    if seg.status != "ok":
        return SteadyStateResult(
            status=seg.status,
            method="dp",
            candidate_index=None,
            candidate_time=None,
            start_index=None,
            start_time=None,
            accepted=None,
            objective_value=None,
            n=seg.n,
            segmentation=seg,
            metadata=dict(seg.metadata),
        )
    t = int(seg.last_segment_start)
    return SteadyStateResult(
        status=STATUS_CANDIDATE_ONLY,
        method="dp",
        candidate_index=t,
        candidate_time=float(tarr[t]) if tarr is not None else None,
        start_index=t,
        start_time=float(tarr[t]) if tarr is not None else None,
        accepted=None,
        objective_value=float(seg.total_cost),
        n=seg.n,
        diagnostics={
            "n_segments": seg.n_segments,
            "last_segment_cost": seg.segment_costs[-1],
        },
        segmentation=seg,
        metadata=dict(seg.metadata),
    )


def _run_method(
    method: str, y: np.ndarray, tarr, kwargs: Dict[str, Any]
) -> SteadyStateResult:
    if method == "suffix":
        return detect_steady_state_suffix(y, time=tarr, **kwargs)
    if method == "dp":
        cost = kwargs.pop("cost", "gaussian")
        return _from_segmentation(
            segment_dynamic_programming(y, cost, time=tarr, **kwargs), tarr
        )
    if method == "terminal_dp":
        return detect_terminal_segment_dp(y, time=tarr, **kwargs)
    if method == "mser":
        return mser(y, time=tarr, **kwargs)
    raise ValueError(
        f"Unknown method {method!r}; valid: {METHODS} (aliases: {METHOD_ALIASES})"
    )


def _uses_tau(method: str, kw: Dict[str, Any]) -> bool:
    """Whether ``tau_int`` influences this method call (so refinement matters)."""
    if "tau_info" in kw:  # caller fixed tau_int explicitly
        return False
    if method == "suffix":
        if kw.get("n_blocks") is not None:
            return kw.get("min_suffix_size") is None
        return kw.get("block_width", "auto") == "auto"
    if method == "dp":
        return (
            kw.get("block_width") == "auto"
            or kw.get("penalty") in ("bic_effective", "bic_tau")
            or kw.get("min_segment_size") == "auto"
        )
    if method == "mser":
        return kw.get("batch_size") == "auto"
    if method == "terminal_dp":
        return kw.get("penalty", "bic") in ("bic_effective", "bic_tau")
    return False


def _run_with_tau_refinement(
    method: str,
    y: np.ndarray,
    tarr,
    kw: Dict[str, Any],
    *,
    tail_fraction: float,
    max_iter: int,
) -> SteadyStateResult:
    """Detect with ``tau_int`` estimated on the tail, then refine it on ``y[t*:]``.

    1. ``tau_int`` from the last ``tail_fraction`` of the record.
    2. Detect ``t*`` with it.
    3. Re-estimate ``tau_int`` on ``y[min(t*, tail_start):]``. The window only
       ever *extends* the tail window: a ``t*`` inside the tail would leave too
       few samples for a reliable estimate, so the tail estimate is kept and the
       case is flagged (it also means the tail may not be fully steady).
    4. Stop when the implied block width ``round(tau_int)`` no longer changes
       (the next run would reproduce the same result), when the re-estimate is
       invalid, when there is no candidate, or after ``max_iter`` runs.

    The history is recorded in ``metadata["tau_refinement"]`` and the estimate
    actually used for the returned result is attached as ``autocorrelation``.
    """
    info = estimate_autocorrelation_tail(y, tail_fraction=tail_fraction)
    tail_start = int(info.window_start)
    history = []
    converged = False
    note = None
    start_inside_tail = False
    while True:
        res = _run_method(method, y, tarr, {**kw, "tau_info": info})
        entry: Dict[str, Any] = {
            "iteration": len(history),
            "tau_int_used": float(info.tau_int),
            "tau_window_start": int(info.window_start),
            "candidate_index": res.candidate_index,
        }
        history.append(entry)
        if res.candidate_index is None:
            note = "no candidate returned; tau_int not refined"
            break
        if int(res.candidate_index) > tail_start:
            start_inside_tail = True
        window = min(int(res.candidate_index), tail_start)
        new = estimate_autocorrelation(y, start=window)
        entry["refine_window_start"] = window
        entry["tau_int_refined"] = float(new.tau_int) if new.valid else None
        if not new.valid:
            note = (
                f"tau_int on y[t*:] is invalid ({new.reason}); kept previous estimate"
            )
            break
        if tau_to_width(new.tau_int) == tau_to_width(info.tau_int):
            converged = True
            break
        if len(history) >= max_iter:
            note = f"not converged after tau_max_iter={max_iter} detection runs"
            break
        info = new
    return dataclasses.replace(
        res,
        autocorrelation=info,
        metadata={
            **res.metadata,
            "tau_refinement": {
                "tail_fraction": float(tail_fraction),
                "max_iter": int(max_iter),
                "converged": converged,
                "note": note,
                "start_inside_tail_window": start_inside_tail,
                "iterations": history,
            },
        },
    )


def _with_validation(
    result: SteadyStateResult,
    y: np.ndarray,
    tarr,
    checks: Optional[Dict[str, float]],
    vkw: Dict[str, Any],
) -> SteadyStateResult:
    """Attach a validation to ``result`` and set status/start accordingly."""
    if result.candidate_index is None:
        return result
    v = validate_steady_state(y, result.candidate_index, checks=checks, **vkw)
    if v.accepted is None:
        status, start = STATUS_CANDIDATE_ONLY, result.candidate_index
    elif v.accepted:
        status, start = STATUS_ACCEPTED, result.candidate_index
    else:
        status, start = STATUS_REJECTED, None
    return dataclasses.replace(
        result,
        status=status,
        accepted=v.accepted,
        start_index=start,
        start_time=(
            float(tarr[start]) if (tarr is not None and start is not None) else None
        ),
        validation=v,
        diagnostics={
            **result.diagnostics,
            **{f"validation_{k}": x for k, x in v.diagnostics.items()},
        },
    )


def detect_steady_state(
    y,
    *,
    time=None,
    method: str = "suffix",
    checks: Optional[Dict[str, float]] = None,
    validation_kwargs: Optional[Dict[str, Any]] = None,
    tau_max_iter: int = TAU_MAX_ITER,
    tau_tail_fraction: float = DEFAULT_TAIL_FRACTION,
    **method_kwargs,
) -> SteadyStateResult:
    """Detect a steady-state start with one method, optionally gated.

    Parameters
    ----------
    y : array-like
        1-D series.
    time : array-like, optional
        Time axis (same length); only used for reporting times.
    method : {"suffix", "dp", "terminal_dp", "mser"}
        Locator. ``"dp"`` takes the start of the last segment of a global
        segmentation (pass ``cost=...`` and DP options). Aliases:
        ``"segmentation"``/``"dynamic_programming"`` → ``"dp"``,
        ``"terminal"`` → ``"terminal_dp"``.
    checks : dict, optional
        Validation thresholds (see :mod:`.validation`). When given, the
        candidate is gated and ``status`` becomes ``"accepted"`` or
        ``"rejected"``. When omitted, ``status`` stays ``"candidate_only"``
        and no acceptance is claimed.
    validation_kwargs : dict, optional
        Extra keyword arguments for :func:`validate_steady_state`
        (``block_width``, ``acf_lags``, ``run_adf`` …).
    tau_max_iter : int
        When the call depends on ``tau_int`` ("auto" block/batch width,
        ``n_blocks``, ``min_segment_size="auto"``, ``penalty="bic_effective"`` or ``"bic_tau"``)
        and no ``tau_info`` is passed, ``tau_int`` is first estimated on the
        tail of the record and then re-estimated on the detected steady
        segment, re-running detection until ``round(tau_int)`` stops changing,
        for at most this many detection runs. ``1`` = tail estimate only.
        The history is in ``metadata["tau_refinement"]``.
    tau_tail_fraction : float
        Fraction of the record (from the end) used for the initial estimate.
    **method_kwargs :
        Forwarded to the locator (e.g. ``objective``, ``block_width``,
        ``min_index``, ``cost``, ``penalty`` …).

    Returns
    -------
    SteadyStateResult
    """
    y = np.asarray(y, dtype=float)
    tarr = _as_time(y, time)
    m = METHOD_ALIASES.get(method, method)
    if (
        isinstance(tau_max_iter, bool)
        or int(tau_max_iter) != tau_max_iter
        or tau_max_iter < 1
    ):
        raise ValueError(
            f"tau_max_iter must be a positive integer; got {tau_max_iter!r}."
        )
    kw = dict(method_kwargs)
    if m in METHODS and _uses_tau(m, kw):
        result = _run_with_tau_refinement(
            m, y, tarr, kw, tail_fraction=tau_tail_fraction, max_iter=int(tau_max_iter)
        )
    else:
        result = _run_method(m, y, tarr, kw)
    if checks is not None or validation_kwargs:
        result = _with_validation(
            result, y, tarr, checks, dict(validation_kwargs or {})
        )
    return result


def locate_and_validate(
    y,
    *,
    time=None,
    method: str = "suffix",
    checks: Optional[Dict[str, float]] = None,
    search_next: bool = False,
    max_candidates: int = 5,
    validation_kwargs: Optional[Dict[str, Any]] = None,
    **method_kwargs,
) -> SteadyStateResult:
    """Locate a candidate, validate it, and optionally try alternatives.

    With ``search_next=False`` (default) this is :func:`detect_steady_state`.
    With ``search_next=True`` and ``method="suffix"``, if the best candidate
    is rejected the other *local minima* of the objective curve are validated
    in increasing objective order, up to ``max_candidates`` in total. Every trial is recorded in
    ``metadata["validation_trials"]``. Other methods yield a single
    candidate, so ``search_next`` has no effect for them and this is noted.

    Returns
    -------
    SteadyStateResult
        Accepted candidate if one was found, otherwise the *first* candidate
        with ``status="rejected"`` and the full trial list.
    """
    y = np.asarray(y, dtype=float)
    tarr = _as_time(y, time)
    vkw = dict(validation_kwargs or {})
    first = detect_steady_state(
        y,
        time=tarr,
        method=method,
        checks=checks,
        validation_kwargs=vkw,
        **method_kwargs,
    )
    if not search_next or first.status != STATUS_REJECTED or checks is None:
        return first
    m = METHOD_ALIASES.get(method, method)
    trials = [
        {
            "candidate_index": first.candidate_index,
            "accepted": False,
            "failed_checks": list(first.validation.failed_checks),
        }
    ]
    if m != "suffix":
        return dataclasses.replace(
            first,
            metadata={
                **first.metadata,
                "validation_trials": trials,
                "search_next": f"not applicable to method {m!r}",
            },
        )
    cands = np.asarray(first.metadata["candidates"])
    obj = np.asarray(first.metadata["objective_curve"], dtype=float)
    widths = np.asarray(
        first.metadata.get("block_widths", np.ones(cands.size)), dtype=int
    )
    # Adjacent suffixes are near-identical, so alternatives are the *local
    # minima* of the objective curve, tried in increasing objective order and
    # skipped when they lie within one block width of a candidate already tried.
    order = [int(i) for i in _local_minima(obj)]
    order.sort(key=lambda i: obj[i])
    tried = [int(first.candidate_index)]
    for pos in order:
        if len(trials) >= max(1, int(max_candidates)):
            break
        t = int(cands[pos])
        if any(abs(t - u) < int(widths[pos]) for u in tried):
            continue
        tried.append(t)
        v = validate_steady_state(y, t, checks=checks, **vkw)
        trials.append(
            {
                "candidate_index": t,
                "accepted": bool(v.accepted),
                "failed_checks": list(v.failed_checks),
            }
        )
        if v.accepted:
            return dataclasses.replace(
                first,
                status=STATUS_ACCEPTED,
                accepted=True,
                candidate_index=t,
                candidate_time=float(tarr[t]) if tarr is not None else None,
                start_index=t,
                start_time=float(tarr[t]) if tarr is not None else None,
                objective_value=float(obj[pos]),
                validation=v,
                diagnostics={
                    **{
                        k: x
                        for k, x in first.diagnostics.items()
                        if not k.startswith("validation_")
                    },
                    **{f"validation_{k}": x for k, x in v.diagnostics.items()},
                },
                metadata={
                    **first.metadata,
                    "validation_trials": trials,
                    "search_next": True,
                },
            )
    return dataclasses.replace(
        first,
        metadata={**first.metadata, "validation_trials": trials, "search_next": True},
    )


def _local_minima(obj: np.ndarray) -> np.ndarray:
    """Positions that are finite and no larger than both neighbours."""
    v = np.where(np.isfinite(obj), obj, np.inf)
    n = v.size
    if n == 0:
        return np.array([], dtype=int)
    left = np.concatenate([[np.inf], v[:-1]])
    right = np.concatenate([v[1:], [np.inf]])
    mask = np.isfinite(v) & (v <= left) & (v <= right)
    return np.flatnonzero(mask)


# --------------------------------------------------------------------------- #
# serialization
# --------------------------------------------------------------------------- #
_CURVE_KEYS = (
    "candidates",
    "objective_curve",
    "components_raw",
    "components_normalized",
    "mser_curve",
    "prefix_curve",
    "terminal_curve",
    "prefix_k",
    "k_search",
)


def _jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f  # NaN/inf are kept as floats; json.dumps emits NaN/Infinity by default
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {
            f.name: _jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)
        }
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    return str(obj)


def result_to_dict(
    result: Union[SteadyStateResult, SegmentationResult, ValidationResult],
    *,
    include_curves: bool = False,
) -> Dict[str, Any]:
    """JSON-safe dict of a result. Curves/arrays in ``metadata`` are dropped unless requested."""
    d = _jsonable(result)
    if not include_curves and isinstance(d, dict):
        for key in ("metadata",):
            if isinstance(d.get(key), dict):
                d[key] = {k: v for k, v in d[key].items() if k not in _CURVE_KEYS}
        seg = d.get("segmentation")
        if isinstance(seg, dict) and isinstance(seg.get("metadata"), dict):
            seg["metadata"] = {
                k: v for k, v in seg["metadata"].items() if k not in _CURVE_KEYS
            }
    return d


def result_to_json(
    result, path: Optional[str] = None, *, include_curves: bool = False, indent: int = 2
) -> str:
    """Serialize a result to JSON; write it to ``path`` if given."""
    text = json.dumps(
        result_to_dict(result, include_curves=include_curves), indent=indent
    )
    if path is not None:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
    return text


def results_to_dataframe(
    results: Union[Dict[str, SteadyStateResult], Sequence[SteadyStateResult]],
) -> pd.DataFrame:
    """One flat row per result (see :meth:`SteadyStateResult.to_record`)."""
    if isinstance(results, dict):
        rows = [r.to_record(member=k) for k, r in results.items()]
    else:
        rows = [r.to_record() for r in results]
    return pd.DataFrame(rows)
