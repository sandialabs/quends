"""Asymmetric / terminal-state dynamic programming (Family C).

The prefix ``y[0:t]`` may contain several transient regimes, modelled by a
*transient* segment cost and segmented by exact DP; the final segment
``y[t:n]`` is explicitly designated the steady state and scored by a
*terminal* cost (typically stationary AR(p)):

.. math::

    J(t) = \\min_k \\big[ D_{\\mathrm{tr}}(k, t) \\big] + C_{\\mathrm{ss}}(t, n) + P.

Two modes are provided because the two costs need not share a scale:

* ``"unified_likelihood"`` (Mode C1, default) — both costs on the ``-2 log L``
  scale, so they add and a BIC-type penalty applies to the whole model
  (``k * d_tr + d_ss`` parameters). SSE-scale transient costs are put on the
  likelihood scale via their ``loglik=True`` option; this is part of the
  mode's documented contract and is recorded in ``metadata``.
* ``"normalized_mixture"`` (Mode C2, **experimental**) — each term is
  normalised across candidates and combined as
  ``(1 - lambda) * D_tilde + lambda * C_tilde``. ``lambda_`` must be supplied;
  no value is claimed to be preferable. The penalty is used only to choose
  ``k`` inside the prefix term.

``t = 0`` is always a candidate (no transient at all), which is how a
stationary-from-the-start record is represented. There is no default lower
bound on ``t``.
"""

from __future__ import annotations

import inspect
import math
import time as _time
from typing import Any, Dict, Optional, Sequence

import numpy as np

from .autocorrelation import estimate_autocorrelation_tail
from .costs import SegmentCost, build_segment_cost
from .dynamic_programming import PENALTIES, _dp_tables, _resolve_candidates, _traceback
from .results import (
    STATUS_CANDIDATE_ONLY,
    STATUS_NO_ADMISSIBLE,
    AutocorrelationInfo,
    SegmentationResult,
    SteadyStateResult,
)
from .suffix import normalize_scores

MODES = ("unified_likelihood", "normalized_mixture")


def _to_loglik_scale(cost_obj: SegmentCost, label: str) -> SegmentCost:
    """Return a likelihood-scale version of ``cost_obj`` (rebuilding if needed)."""
    if cost_obj.cost_scale == "neg2loglik":
        return cost_obj
    cls = type(cost_obj)
    accepted = inspect.signature(cls.__init__).parameters
    if "loglik" not in accepted:
        raise ValueError(
            f"{label} cost {cost_obj.name!r} is on the '{cost_obj.cost_scale}' scale and has no "
            "likelihood form; mode='unified_likelihood' needs both costs on the -2 log L scale."
        )
    params = {
        k: v for k, v in cost_obj.parameters.items() if k in accepted and k != "loglik"
    }
    return cls(**params, loglik=True)


def _mixed_penalty(
    penalty: str,
    k_tr: int,
    d_tr: int,
    d_ss: int,
    n: int,
    n_eff: Optional[float],
    tau_tr: float = 1.0,
    tau_ss: float = 1.0,
) -> float:
    """Penalty for ``k_tr`` transient segments plus one terminal segment.

    For ``"bic_tau"`` each part is scaled by its own factor: ``tau_int`` for a
    cost that ignores serial dependence, ``1`` for one that models it (``ar``).
    """
    if penalty == "none":
        return 0.0
    n_par = k_tr * d_tr + d_ss
    if penalty == "bic_tau":
        # log of the EFFECTIVE sample size for each part (see penalty_value).
        return tau_tr * k_tr * d_tr * math.log(
            max(n / tau_tr, 1.0 + 1e-12)
        ) + tau_ss * d_ss * math.log(max(n / tau_ss, 1.0 + 1e-12))
    if penalty == "bic":
        return n_par * math.log(n)
    if penalty == "bic_effective":
        if n_eff is None:
            raise ValueError(
                "penalty='bic_effective' requires a valid effective sample size."
            )
        return n_par * math.log(float(n_eff))
    if penalty == "mdl":
        return n_par * math.log(n) + k_tr * math.log(n)  # k_tr breakpoints
    raise ValueError(f"Unknown penalty {penalty!r}; valid: {PENALTIES}")


def detect_terminal_segment_dp(
    y,
    *,
    time=None,
    transient_cost="linear",
    terminal_cost="ar",
    mode: str = "unified_likelihood",
    max_transient_segments: int = 3,
    penalty: str = "bic",
    min_segment_size: Optional[int] = None,
    min_terminal_size: Optional[int] = None,
    lambda_: Optional[float] = None,
    normalize: str = "robust_05_95",
    min_index: int = 0,
    step: int = 1,
    candidate_indices: Optional[Sequence[int]] = None,
    tau_info: Optional[AutocorrelationInfo] = None,
    transient_cost_kwargs: Optional[Dict[str, Any]] = None,
    terminal_cost_kwargs: Optional[Dict[str, Any]] = None,
) -> SteadyStateResult:
    """Find the steady-state start by asymmetric prefix/terminal DP.

    Parameters
    ----------
    y, time :
        Series and optional time axis.
    transient_cost, terminal_cost : str or SegmentCost
        Costs for the prefix regimes and the terminal regime.
    mode : {"unified_likelihood", "normalized_mixture"}
        See module docstring. ``"normalized_mixture"`` is experimental.
    max_transient_segments : int
        Largest number of transient regimes considered (``k = 1..K``).
        ``t = 0`` (no transient) is always also considered.
    penalty : {"none", "bic", "bic_effective", "mdl"}
    min_segment_size : int, optional
        Minimum transient-segment length (defaults to the transient cost's
        ``min_size``).
    min_terminal_size : int, optional
        Minimum steady-state length (defaults to the terminal cost's
        ``min_size``).
    lambda_ : float
        Mixture weight in ``[0, 1]`` for ``"normalized_mixture"``. Required
        in that mode; ignored otherwise.
    normalize : {"none", "robust_05_95"}
        Normalisation used by ``"normalized_mixture"``.
    min_index, step, candidate_indices :
        Candidate-grid controls for ``t`` (and prefix breakpoints).
    tau_info : AutocorrelationInfo, optional
        For ``penalty="bic_effective"``.
    transient_cost_kwargs, terminal_cost_kwargs : dict, optional
        Constructor kwargs when the costs are given by name.

    Returns
    -------
    SteadyStateResult
        ``status`` is ``"candidate_only"`` or ``"no_admissible_segmentation"``.
        The prefix segmentation is attached as ``segmentation``.
    """
    t0 = _time.perf_counter()
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("y must be a non-empty 1-D array.")
    if not np.all(np.isfinite(y)):
        raise ValueError("y contains NaN or inf; clean the series first.")
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; valid: {MODES}")
    if penalty not in PENALTIES:
        raise ValueError(f"Unknown penalty {penalty!r}; valid: {PENALTIES}")
    if int(max_transient_segments) < 1:
        raise ValueError("max_transient_segments must be >= 1.")
    if candidate_indices is not None and step != 1:
        raise ValueError("Use either candidate_indices or step > 1, not both.")
    n = int(y.size)
    tarr = None
    if time is not None:
        tarr = np.asarray(time, dtype=float)
        if tarr.shape != y.shape:
            raise ValueError("time must have the same length as y.")

    tr_kw = dict(transient_cost_kwargs or {})
    ss_kw = dict(terminal_cost_kwargs or {})
    tr = build_segment_cost(transient_cost, **tr_kw)
    ss = build_segment_cost(terminal_cost, **ss_kw)
    converted = {}
    if mode == "unified_likelihood":
        if tr.cost_scale != "neg2loglik":
            tr = _to_loglik_scale(tr, "transient")
            converted["transient"] = "rebuilt with loglik=True"
        if ss.cost_scale != "neg2loglik":
            ss = _to_loglik_scale(ss, "terminal")
            converted["terminal"] = "rebuilt with loglik=True"
    else:
        if lambda_ is None or not (0.0 <= float(lambda_) <= 1.0):
            raise ValueError("mode='normalized_mixture' requires lambda_ in [0, 1].")

    n_eff = None
    if penalty == "bic_effective":
        if tau_info is None:
            tau_info = estimate_autocorrelation_tail(y)
        if not tau_info.valid:
            raise ValueError(
                f"penalty='bic_effective' needs a valid tau_int: {tau_info.reason}"
            )
        n_eff = n / float(tau_info.tau_int)
    tau_tr = tau_ss = 1.0
    if penalty == "bic_tau":
        if tau_info is None:
            tau_info = estimate_autocorrelation_tail(y)
        if not tau_info.valid:
            raise ValueError(
                f"penalty='bic_tau' needs a valid tau_int: {tau_info.reason}"
            )
        tau_tr = 1.0 if tr.handles_autocorrelation else float(tau_info.tau_int)
        tau_ss = 1.0 if ss.handles_autocorrelation else float(tau_info.tau_int)

    tr.fit(y, tarr)
    ss.fit(y, tarr)
    min_tr = int(
        tr.min_size if min_segment_size is None else max(tr.min_size, min_segment_size)
    )
    min_ss = int(
        ss.min_size
        if min_terminal_size is None
        else max(ss.min_size, min_terminal_size)
    )
    K = int(max_transient_segments)
    cands = _resolve_candidates(n, candidate_indices, step, int(min_index))
    D, P = _dp_tables(tr, n, K, min_tr, cands)

    # terminal candidates: t in cands with n - t >= min_ss (t = n excluded)
    t_cands = cands[((n - cands) >= min_ss) & (cands >= int(min_index))]
    if t_cands.size == 0:
        return _no_admissible(
            n,
            tr,
            ss,
            mode,
            penalty,
            t0,
            "no candidate leaves a terminal segment long enough",
        )

    # best prefix per candidate (with k selected by the penalty), and terminal cost
    prefix_best = np.full(t_cands.size, math.inf)
    prefix_k = np.zeros(t_cands.size, dtype=int)
    term = np.full(t_cands.size, math.inf)
    for i, t in enumerate(t_cands):
        t = int(t)
        term[i] = ss.cost(t, n)
        if t == 0:
            prefix_best[i], prefix_k[i] = 0.0, 0
            continue
        for k in range(1, K + 1):
            dk = float(D[k, t])
            if not np.isfinite(dk):
                continue
            val = dk + (
                _mixed_penalty(penalty, k, tr.n_params, 0, n, n_eff, tau_tr, tau_ss)
                if mode == "unified_likelihood"
                else 0.0
            )
            if val < prefix_best[i]:
                prefix_best[i], prefix_k[i] = val, k

    if mode == "unified_likelihood":
        # add the terminal-segment parameter cost once
        J = (
            prefix_best
            + term
            + _mixed_penalty(
                penalty, 0, tr.n_params, ss.n_params, n, n_eff, tau_tr, tau_ss
            )
        )
        # NB: penalty for k transient segments was added inside prefix_best; the
        # d_ss term is added here so J = D_tr + C_ss + P(k*d_tr + d_ss).
    else:
        Dn = normalize_scores(
            np.where(np.isfinite(prefix_best), prefix_best, np.nan), normalize
        )
        Cn = normalize_scores(np.where(np.isfinite(term), term, np.nan), normalize)
        lam = float(lambda_)
        J = (1.0 - lam) * Dn + lam * Cn
    J = np.where(np.isfinite(J), J, np.nan)
    if not np.any(np.isfinite(J)):
        return _no_admissible(
            n, tr, ss, mode, penalty, t0, "every candidate has an infinite objective"
        )

    i_star = int(np.nanargmin(J))
    t_star = int(t_cands[i_star])
    k_star = int(prefix_k[i_star])
    bps = _traceback(P, k_star, t_star) if k_star >= 1 else []
    edges = [0] + bps + [t_star]
    seg_costs = (
        [tr.cost(edges[j], edges[j + 1]) for j in range(len(edges) - 1)]
        if k_star
        else []
    )
    all_bps = bps + ([t_star] if t_star > 0 else [])
    segmentation = SegmentationResult(
        breakpoints=all_bps,
        breakpoint_times=(
            [float(tarr[b]) for b in all_bps] if tarr is not None else None
        ),
        total_cost=float(J[i_star]),
        segment_costs=seg_costs + [float(term[i_star])],
        n_segments=k_star + 1,
        cost_name=f"{tr.name}+{ss.name}",
        penalty_name=penalty,
        penalty_value=(
            float(
                _mixed_penalty(
                    penalty, k_star, tr.n_params, ss.n_params, n, n_eff, tau_tr, tau_ss
                )
            )
            if mode == "unified_likelihood"
            else math.nan
        ),
        n=n,
        status="ok",
        metadata={"transient_segments": k_star, "terminal_start": t_star},
    )
    diag: Dict[str, Any] = {
        "prefix_cost": float(prefix_best[i_star]),
        "terminal_cost": float(term[i_star]),
        "transient_segments": k_star,
    }
    if hasattr(ss, "diagnostics") and n - t_star >= ss.min_size:
        try:
            diag["terminal_fit"] = ss.diagnostics(t_star, n)
        except Exception:  # noqa: BLE001 - diagnostics are best-effort extras
            pass
    return SteadyStateResult(
        status=STATUS_CANDIDATE_ONLY,
        method="terminal_dp",
        candidate_index=t_star,
        candidate_time=float(tarr[t_star]) if tarr is not None else None,
        start_index=t_star,
        start_time=float(tarr[t_star]) if tarr is not None else None,
        accepted=None,
        objective_value=float(J[i_star]),
        n=n,
        diagnostics=diag,
        segmentation=segmentation,
        autocorrelation=tau_info,
        metadata={
            "mode": mode,
            "penalty": penalty,
            "lambda": float(lambda_) if mode == "normalized_mixture" else None,
            "normalize": normalize if mode == "normalized_mixture" else None,
            "transient_cost": tr.name,
            "transient_params": tr.parameters,
            "terminal_cost": ss.name,
            "terminal_params": ss.parameters,
            "scale_conversion": converted,
            "max_transient_segments": K,
            "min_segment_size": min_tr,
            "min_terminal_size": min_ss,
            "min_index": int(min_index),
            "step": int(step),
            "candidates": t_cands,
            "objective_curve": J,
            "prefix_curve": prefix_best,
            "terminal_curve": term,
            "prefix_k": prefix_k,
            "n_eff": n_eff,
            "penalty_tau_factors": (
                {"transient": tau_tr, "terminal": tau_ss}
                if penalty == "bic_tau"
                else None
            ),
            "runtime_s": _time.perf_counter() - t0,
        },
    )


def _no_admissible(n, tr, ss, mode, penalty, t0, reason):
    return SteadyStateResult(
        status=STATUS_NO_ADMISSIBLE,
        method="terminal_dp",
        candidate_index=None,
        candidate_time=None,
        start_index=None,
        start_time=None,
        accepted=None,
        objective_value=None,
        n=n,
        metadata={
            "reason": reason,
            "mode": mode,
            "penalty": penalty,
            "transient_cost": tr.name,
            "terminal_cost": ss.name,
            "runtime_s": _time.perf_counter() - t0,
        },
    )
