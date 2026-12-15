"""Typed result objects for the steady-state segmentation framework.

Every public detector in :mod:`quends.steady_state` returns one of the
dataclasses defined here rather than a bare tuple, so downstream code (and the
later benchmarking phase) can read fields by name and serialise them uniformly.

Index conventions
-----------------
All indices are **0-based positions into the analysed array**. Segments are
half-open: a segment covering ``y[a], ..., y[b-1]`` is written ``[a, b)``.
``breakpoints`` lists the indices at which a *new* segment begins, so a
segmentation into ``K`` segments has ``K - 1`` breakpoints, all strictly inside
``(0, n)``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

# Allowed values of :attr:`SteadyStateResult.status`.
STATUS_ACCEPTED = "accepted"
STATUS_CANDIDATE_ONLY = "candidate_only"
STATUS_REJECTED = "rejected"
STATUS_INSUFFICIENT_DATA = "insufficient_data"
STATUS_NO_ADMISSIBLE = "no_admissible_segmentation"

VALID_STATUSES = (
    STATUS_ACCEPTED,
    STATUS_CANDIDATE_ONLY,
    STATUS_REJECTED,
    STATUS_INSUFFICIENT_DATA,
    STATUS_NO_ADMISSIBLE,
)


def _flatten_for_record(prefix: str, mapping: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten a one-level dict into ``{prefix_key: value}`` for tabular export."""
    out: Dict[str, Any] = {}
    for key, value in mapping.items():
        if isinstance(value, dict):
            # Keep it one level deep: nested dicts are stringified.
            out[f"{prefix}{key}"] = str(value)
        else:
            out[f"{prefix}{key}"] = value
    return out


@dataclass
class AutocorrelationInfo:
    """Integrated autocorrelation time and derived effective sample size.

    Attributes
    ----------
    tau_int : float
        Integrated autocorrelation time in *samples* (``>= 1``).
    ess : float
        Effective sample size ``n / tau_int``.
    n : int
        Number of samples the estimate was made from.
    max_lag : int
        Largest lag used when estimating the autocorrelation function.
    method : str
        Name of the estimator (``"geyer_positive_pair"``).
    valid : bool
        ``False`` when the estimate should not be trusted (too-short or
        constant input). Callers must check this instead of using ``tau_int``
        blindly.
    reason : str or None
        Why ``valid`` is ``False``, when it is.
    window_start : int
        Index (in the series passed to the estimator) of the first sample used.
        ``0`` means the whole record; the default "auto" estimate uses the tail,
        so this is typically ``n_total // 2``. ``n`` counts samples from here on.
    """

    tau_int: float
    ess: float
    n: int
    max_lag: int
    method: str
    valid: bool = True
    reason: Optional[str] = None
    window_start: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SegmentationResult:
    """Output of the classical global-segmentation problem (Family A).

    Attributes
    ----------
    breakpoints : list of int
        Sorted indices where each new segment starts (``K - 1`` entries).
    breakpoint_times : list of float or None
        ``time[b]`` for each breakpoint, when a time axis was supplied.
    total_cost : float
        Sum of segment costs **plus** the model-selection penalty.
    segment_costs : list of float
        Cost of each of the ``K`` segments, in order.
    n_segments : int
        ``K``.
    cost_name : str
        Name of the segment-cost model used.
    penalty_name : str
        Name of the model-selection penalty used.
    penalty_value : float
        Numerical value of the penalty term that was added.
    n : int
        Number of observations segmented (after any blocking).
    status : str
        ``"ok"`` or ``"no_admissible_segmentation"``.
    metadata : dict
        Free-form extras (blocking information, index mapping, per-``K``
        search table, runtime, ...).
    """

    breakpoints: List[int]
    breakpoint_times: Optional[List[float]]
    total_cost: float
    segment_costs: List[float]
    n_segments: int
    cost_name: str
    penalty_name: str
    penalty_value: float
    n: int
    status: str = "ok"
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def segments(self) -> List[tuple]:
        """Return the ``K`` half-open ``(start, end)`` index pairs."""
        edges = [0] + list(self.breakpoints) + [self.n]
        return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]

    @property
    def last_segment_start(self) -> int:
        """Start index of the final segment (``0`` when ``K == 1``)."""
        return int(self.breakpoints[-1]) if self.breakpoints else 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationResult:
    """Outcome of :func:`quends.steady_state.validate_steady_state`.

    Attributes
    ----------
    accepted : bool or None
        ``True`` if every *gated* check passed, ``False`` if any failed, and
        ``None`` if no thresholds were supplied (diagnostics only).
    diagnostics : dict
        Every computed diagnostic, gated or not.
    failed_checks : list of str
        Names of the gated checks that failed.
    checks : dict
        The thresholds that were applied (echoed back for provenance).
    start_index : int
        The suffix start that was validated.
    n_suffix : int
        Number of samples in the validated suffix.
    """

    accepted: Optional[bool]
    diagnostics: Dict[str, Any]
    failed_checks: List[str]
    checks: Dict[str, Any]
    start_index: int
    n_suffix: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SteadyStateResult:
    """Output of every steady-state locator (Families B and C, MSER, DP wrapper).

    Attributes
    ----------
    status : str
        One of :data:`VALID_STATUSES`.
    method : str
        Locator name (``"dp"``, ``"suffix"``, ``"mser"``, ``"terminal_dp"``).
    candidate_index : int or None
        Index proposed by the locator, before any validation.
    candidate_time : float or None
        ``time[candidate_index]`` when a time axis was supplied.
    start_index : int or None
        The index to trim at. Equal to ``candidate_index`` when the candidate
        is accepted or when no validation was requested; ``None`` when the
        candidate was rejected or none could be found.
    start_time : float or None
        ``time[start_index]`` when defined.
    accepted : bool or None
        Mirrors :attr:`ValidationResult.accepted` (``None`` = not validated).
    objective_value : float or None
        Value of the locator objective at the candidate.
    n : int
        Number of observations in the analysed record.
    diagnostics : dict
        Component costs / diagnostics at the candidate.
    validation : ValidationResult or None
        Full validation report, when validation was run.
    segmentation : SegmentationResult or None
        The underlying segmentation, for DP-based locators.
    autocorrelation : AutocorrelationInfo or None
        Autocorrelation estimate used (blocking, penalties, MSER auto batch).
    metadata : dict
        Free-form extras (parameters, runtime, objective curve, ...).
    """

    status: str
    method: str
    candidate_index: Optional[int]
    candidate_time: Optional[float]
    start_index: Optional[int]
    start_time: Optional[float]
    accepted: Optional[bool]
    objective_value: Optional[float]
    n: int
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    validation: Optional[ValidationResult] = None
    segmentation: Optional[SegmentationResult] = None
    autocorrelation: Optional[AutocorrelationInfo] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in VALID_STATUSES:
            raise ValueError(
                f"Invalid status {self.status!r}; expected one of {VALID_STATUSES}."
            )

    # ---- convenience -------------------------------------------------------
    @property
    def n_discarded(self) -> Optional[int]:
        """Samples removed by trimming at ``start_index`` (``None`` if undefined)."""
        return None if self.start_index is None else int(self.start_index)

    @property
    def n_retained(self) -> Optional[int]:
        return None if self.start_index is None else int(self.n - self.start_index)

    @property
    def retained_fraction(self) -> Optional[float]:
        if self.start_index is None or self.n == 0:
            return None
        return float(self.n - self.start_index) / float(self.n)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_record(self, **extra: Any) -> Dict[str, Any]:
        """Flatten to a single tabular row for CSV/DataFrame export.

        Nested objects are flattened one level with a prefix
        (``validation_``, ``autocorrelation_``, ``segmentation_``,
        ``diag_``). ``**extra`` (e.g. ``member=...``, ``column=...``) is
        prepended verbatim.
        """
        rec: Dict[str, Any] = dict(extra)
        rec.update(
            status=self.status,
            method=self.method,
            candidate_index=self.candidate_index,
            candidate_time=self.candidate_time,
            start_index=self.start_index,
            start_time=self.start_time,
            accepted=self.accepted,
            objective=self.objective_value,
            n=self.n,
            n_discarded=self.n_discarded,
            n_retained=self.n_retained,
            retained_fraction=self.retained_fraction,
        )
        rec.update(_flatten_for_record("diag_", self.diagnostics))
        if self.segmentation is not None:
            rec.update(
                segmentation_n_segments=self.segmentation.n_segments,
                segmentation_breakpoints=str(list(self.segmentation.breakpoints)),
                segmentation_cost=self.segmentation.cost_name,
                segmentation_penalty=self.segmentation.penalty_name,
                segmentation_total_cost=self.segmentation.total_cost,
            )
        if self.autocorrelation is not None:
            rec.update(
                autocorrelation_tau_int=self.autocorrelation.tau_int,
                autocorrelation_ess=self.autocorrelation.ess,
                autocorrelation_valid=self.autocorrelation.valid,
                autocorrelation_window_start=self.autocorrelation.window_start,
            )
        if self.validation is not None:
            rec.update(_flatten_for_record("validation_", self.validation.diagnostics))
            rec["validation_failed_checks"] = str(self.validation.failed_checks)
        # Scalar metadata only; complex entries are dropped from the flat record.
        for key, value in self.metadata.items():
            if isinstance(value, (int, float, str, bool)) or value is None:
                rec[f"meta_{key}"] = value
        return rec


def results_to_records(
    results: Dict[str, SteadyStateResult], **extra: Any
) -> List[Dict[str, Any]]:
    """Flatten a ``{member_name: SteadyStateResult}`` mapping into rows.

    The ``member`` key is taken from the mapping key. Use
    ``pandas.DataFrame(results_to_records(...))`` to build a table.
    """
    return [res.to_record(member=name, **extra) for name, res in results.items()]
