"""``TrimStrategy`` adapter so the DP/suffix detectors plug into ``DataStream.trim``.

The adapter keeps the existing trim contract (time-based slice, ``trim_metadata``
with ``sss_start``) and adds the full :class:`SteadyStateResult` to the
metadata. Two deliberate deviations from the classical strategies, both
opt-in/opt-out and documented:

* **No ADF pre-check by default.** The classical strategies assume the whole
  series is stationary before looking for a start; the DP/suffix methods are
  designed for records that begin *non*-stationary, so the pre-check would
  reject exactly the inputs they exist for. Pass ``require_stationary=True``
  to restore it.
* **No leading-nonpositive drop and no ``start_time`` floor by default.** The
  first observation is an admissible start. ``start_time`` and
  ``drop_leading_nonpositive`` still work when set explicitly.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd

from quends.base.data_stream import DataStream
from quends.base.trim import TrimStrategy

from .api import METHOD_ALIASES, METHODS, detect_steady_state
from .results import SteadyStateResult


class DynamicProgrammingTrimStrategy(TrimStrategy):
    """Trim to the steady state located by a :mod:`quends.steady_state` detector.

    One adapter serves all four detectors. Callers normally reach it through
    ``DataStream.trim(column, method="suffix" | "dp" | "terminal_dp" | "mser",
    **detector_options)``, which names the detector in ``method=`` and passes
    the detector's own options flat; this constructor is the explicit form.

    Parameters
    ----------
    window_size : int, optional
        For ``detector="suffix"`` this is the block width of the block
        diagnostics (``None`` → ``"auto"`` = ``round(tau_int)``). Ignored by
        the other detectors unless it is forwarded in ``detector_kwargs``.
    start_time : float, optional
        Ignore samples with ``time < start_time``. ``None`` (default) means
        no floor at all.
    detector : {"suffix", "dp", "terminal_dp", "mser"}
        Which locator to run (see :func:`quends.steady_state.detect_steady_state`).
        Set from ``method=`` when built through
        :func:`~quends.base.trim.build_trim_strategy`.
    checks : dict, optional
        Validation thresholds. When given, only an *accepted* candidate
        produces a non-empty trim; a rejected one yields the usual empty
        error result with the failed checks in the message.
    detector_kwargs, validation_kwargs : dict, optional
        Forwarded to the detector / validator.
    require_stationary : bool
        Run the classical ADF pre-check first (default ``False``).
    drop_leading_nonpositive : bool
        Drop a leading run of ``<= 0`` samples first (default ``False``).

    Attributes
    ----------
    last_result : SteadyStateResult or None
        The detector output from the most recent ``apply``.
    """

    def __init__(
        self,
        window_size: Optional[int] = None,
        start_time: Optional[float] = None,
        *,
        detector: str = "suffix",
        checks: Optional[Dict[str, float]] = None,
        detector_kwargs: Optional[Dict[str, Any]] = None,
        validation_kwargs: Optional[Dict[str, Any]] = None,
        require_stationary: bool = False,
        drop_leading_nonpositive: bool = False,
        **kwargs: Any,
    ):
        super().__init__(window_size=window_size, start_time=start_time, **kwargs)
        det = METHOD_ALIASES.get(detector, detector)
        if det not in METHODS:
            raise ValueError(
                f"Unknown detector {detector!r}; valid: {METHODS} (aliases: {METHOD_ALIASES})"
            )
        self.detector = det
        self.checks = dict(checks) if checks else None
        self.detector_kwargs = dict(detector_kwargs or {})
        self.validation_kwargs = dict(validation_kwargs or {})
        self.require_stationary = bool(require_stationary)
        self.drop_leading_nonpositive = bool(drop_leading_nonpositive)
        self.last_result: Optional[SteadyStateResult] = None

    @property
    def method_name(self) -> str:
        return "dynamic_programming"

    # -- template hooks ---------------------------------------------------
    def apply(
        self,
        data_stream: DataStream,
        column_name: str,
        _stationary_checked: bool = False,
        **kwargs: Any,
    ):
        skip_check = _stationary_checked or not self.require_stationary
        return super().apply(
            data_stream, column_name, _stationary_checked=skip_check, **kwargs
        )

    def _preprocess(self, data_stream: DataStream, column_name: str) -> pd.DataFrame:
        if "time" not in data_stream.data.columns:
            raise ValueError(
                "Steady-state detection requires a 'time' column, but none was "
                f"found (columns: {list(data_stream.data.columns)})."
            )
        data = data_stream.data
        if self.start_time is not None:
            data = data[data["time"] >= self.start_time]
        data = data.reset_index(drop=True)
        if self.drop_leading_nonpositive:
            non_zero_index = data[data[column_name] > 0].index.min()
            if non_zero_index is not None and non_zero_index > 0:
                data = data.loc[non_zero_index:].reset_index(drop=True)
        return data

    def _detection_method(
        self, data: pd.DataFrame, column_name: str
    ) -> Optional[float]:
        y = data[column_name].to_numpy(dtype=float)
        t = data["time"].to_numpy(dtype=float)
        if y.size == 0:
            self.last_result = None
            return None
        dkw = dict(self.detector_kwargs)
        if self.detector == "suffix" and "block_width" not in dkw:
            dkw["block_width"] = (
                "auto" if self.window_size is None else int(self.window_size)
            )
        result = detect_steady_state(
            y,
            time=t,
            method=self.detector,
            checks=self.checks,
            validation_kwargs=self.validation_kwargs or None,
            **dkw,
        )
        self.last_result = result
        if result.start_index is None:
            return None
        return float(t[result.start_index])

    def _create_success_result(
        self, data_stream, column_name, steady_state_start_time, kwargs
    ):
        result = super()._create_success_result(
            data_stream, column_name, steady_state_start_time, kwargs
        )
        res = self.last_result
        if res is not None:
            extra = {
                "method": f"dynamic_programming:{res.method}",
                "status": res.status,
                "candidate_index": res.candidate_index,
                "start_index": res.start_index,
                "n_discarded": res.n_discarded,
                "accepted": res.accepted,
                "steady_state_result": res,
            }
            result.trim_metadata.update(extra)
            kwargs.update(
                {k: v for k, v in extra.items() if k != "steady_state_result"}
            )
        return result

    def _create_error_result(self, data_stream, kwargs, message):
        res = self.last_result
        if res is not None:
            detail = f" [detector={res.method}, status={res.status}"
            if res.validation is not None and res.validation.failed_checks:
                detail += f", failed_checks={res.validation.failed_checks}"
            reason = res.metadata.get("reason")
            if reason:
                detail += f", reason={reason}"
            message = message + detail + "]"
        result = super()._create_error_result(data_stream, kwargs, message)
        if res is not None:
            result.trim_metadata["steady_state_result"] = res
            result.trim_metadata["status"] = res.status
        return result


#: Neutral spelling: the adapter drives every detector, not only the DP one.
SteadyStateTrimStrategy = DynamicProgrammingTrimStrategy
