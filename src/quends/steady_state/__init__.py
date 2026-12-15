"""Dynamic-programming / global-segmentation steady-state detection.

Three method families share one result type (:class:`SteadyStateResult`):

* **A — generic segmentation** (:func:`segment_dynamic_programming`): exact
  DP over piecewise segment costs, any number of regimes.
* **B — suffix locator** (:func:`detect_steady_state_suffix`): score every
  suffix ``y[t:]`` by stability diagnostics and pick the best by an explicit
  selection rule.
* **C — terminal DP** (:func:`detect_terminal_segment_dp`): transient prefix
  segmented by DP, final segment scored by a dedicated stationary cost.

plus the classical **MSER** baseline (:func:`mser`) and a separate
**validation** layer (:func:`validate_steady_state`) that gates a candidate
with user-supplied thresholds. :func:`detect_steady_state` is the single
entry point that dispatches and optionally validates.

No method applies a hidden lower bound on the steady-state start: the first
observation is admissible unless ``min_index`` is given.
"""

from .api import (
    METHODS,
    detect_steady_state,
    locate_and_validate,
    result_to_dict,
    result_to_json,
    results_to_dataframe,
)
from .autocorrelation import estimate_autocorrelation, resolve_block_width
from .costs import (
    COST_REGISTRY,
    ARCost,
    GaussianCost,
    HuberCost,
    KernelCost,
    L2Cost,
    LinearTrendCost,
    PolynomialTrendCost,
    SegmentCost,
    TrendARCost,
    build_segment_cost,
)
from .dynamic_programming import PENALTIES, penalty_value, segment_dynamic_programming
from .mser import mser, mser_curve
from .results import (
    STATUS_ACCEPTED,
    STATUS_CANDIDATE_ONLY,
    STATUS_INSUFFICIENT_DATA,
    STATUS_NO_ADMISSIBLE,
    STATUS_REJECTED,
    VALID_STATUSES,
    AutocorrelationInfo,
    SegmentationResult,
    SteadyStateResult,
    ValidationResult,
    results_to_records,
)
from .suffix import (
    COMPOSITE_ALIASES,
    COMPOSITE_PRESETS,
    DIAGNOSTIC_NAMES,
    compute_suffix_diagnostics,
    detect_steady_state_suffix,
    resolve_objective,
    select_candidate,
)
from .terminal import MODES as TERMINAL_MODES
from .terminal import detect_terminal_segment_dp
from .validation import VALID_CHECKS, validate_steady_state

__all__ = [
    "detect_steady_state",
    "locate_and_validate",
    "METHODS",
    "result_to_dict",
    "result_to_json",
    "results_to_dataframe",
    "results_to_records",
    "segment_dynamic_programming",
    "penalty_value",
    "PENALTIES",
    "detect_steady_state_suffix",
    "compute_suffix_diagnostics",
    "resolve_objective",
    "select_candidate",
    "COMPOSITE_PRESETS",
    "COMPOSITE_ALIASES",
    "DIAGNOSTIC_NAMES",
    "detect_terminal_segment_dp",
    "TERMINAL_MODES",
    "mser",
    "mser_curve",
    "validate_steady_state",
    "VALID_CHECKS",
    "estimate_autocorrelation",
    "resolve_block_width",
    "SegmentCost",
    "TrendARCost",
    "L2Cost",
    "GaussianCost",
    "LinearTrendCost",
    "PolynomialTrendCost",
    "HuberCost",
    "ARCost",
    "KernelCost",
    "build_segment_cost",
    "COST_REGISTRY",
    "SteadyStateResult",
    "SegmentationResult",
    "ValidationResult",
    "AutocorrelationInfo",
    "STATUS_ACCEPTED",
    "STATUS_CANDIDATE_ONLY",
    "STATUS_REJECTED",
    "STATUS_INSUFFICIENT_DATA",
    "STATUS_NO_ADMISSIBLE",
    "VALID_STATUSES",
]
