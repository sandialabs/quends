from abc import ABC, abstractmethod
from types import MappingProxyType
from typing import Any, Optional

import numpy as np
import pandas as pd
import statsmodels.tsa.stattools as ststls
from statsmodels.robust.scale import mad as _mad

from .data_stream import DataStream
from .history import DataStreamHistoryEntry
from .operations import DataStreamOperation
from .utils import stationarity_value, to_native_types

# def in_jupyter():
#     try:
#         from IPython import get_ipython
#         shell = get_ipython()
#         if shell is None:
#             return False
#         return shell.__class__.__name__ in {"ZMQInteractiveShell"}
#     except Exception:
#         return False
    
class TrimStrategy(ABC):
    """
    Abstract base class describing a trim strategy.
    """

    def __init__(
        self, window_size: int = 10, start_time: float = 0.0, **kwargs
    ):
        self.window_size = window_size
        self.start_time = start_time
        # Store any extra kwargs (like threshold, robust, etc.)
        for key, value in kwargs.items():
            setattr(self, key, value)

    @property
    @abstractmethod
    def method_name(self) -> str:
        """Return the method name for this strategy."""
        pass  # pragma: no cover

    def apply(
        self,
        data_stream: DataStream,
        column_name: str,
        _stationary_checked: bool = False,
        **kwargs: Any,
    ) -> DataStream:
        """
        Template method that defines the trimming workflow.

        ``_stationary_checked`` lets a subclass that has already verified
        stationarity (e.g. :class:`NoiseThresholdTrimStrategy`) skip the
        redundant re-check here without changing behavior.
        """
        # Check stationarity (unless a caller already did it).
        if not _stationary_checked and not self._check_stationary(data_stream, column_name):
            return self._create_error_result(
                data_stream,
                kwargs,
                f"Column '{column_name}' is not stationary. "
                "Steady-state trimming requires stationary data.",
            )

        # Preprocess
        data = self._preprocess(data_stream, column_name)

        # Detect steady state (implemented by subclasses)
        steady_state_start_time = self._detection_method(data, column_name)

        # Handle result
        if steady_state_start_time is not None:
            return self._create_success_result(
                data_stream, column_name, steady_state_start_time, kwargs
            )
        else:
            return self._create_error_result(
                data_stream,
                kwargs,
                f"Steady-state start time could not be determined for column '{column_name}'.",
            )

    def _check_stationary(
        self, data_stream: DataStream, column_name: str
    ) -> bool:
        """Check if the column is stationary."""
        stationary_result = data_stream.is_stationary(column_name)
        return bool(stationarity_value(stationary_result, column_name, False))

    def _preprocess(
        self, data_stream: DataStream, column_name: str
    ) -> pd.DataFrame:
        """Preprocess the data"""
        if "time" not in data_stream.data.columns:
            raise ValueError(
                "Steady-state trimming requires a 'time' column, but none was "
                f"found (columns: {list(data_stream.data.columns)}). Load data "
                "with a time axis (the preprocessing loaders attach one)."
            )
        data = data_stream.data[
            data_stream.data["time"] >= self.start_time
        ].reset_index(drop=True)

        # Skip a leading all/mostly-zero warm-up region (e.g. GX heat-flux traces
        # that sit at ~0 during linear growth). This assumes a non-negative signal
        # that starts near zero, so it is opt-out via ``drop_leading_nonpositive``
        # for signals that legitimately go <= 0 (default True preserves prior
        # behavior — see AUDIT_REPORT H6).
        if getattr(self, "drop_leading_nonpositive", True):
            non_zero_index = data[data[column_name] > 0].index.min()
            if non_zero_index is not None and non_zero_index > 0:
                data = data.loc[non_zero_index:].reset_index(drop=True)

        return data

    def _create_success_result(
        self,
        data_stream: DataStream,
        column_name: str,
        steady_state_start_time: float,
        kwargs: dict,
    ) -> DataStream:
        """Create a successful trimmed result."""
        trimmed_df = data_stream.data[
            data_stream.data["time"] >= steady_state_start_time
        ][["time", column_name]].reset_index(drop=True)

        result = DataStream(trimmed_df, history=data_stream.history)
        result.trim_metadata = {"sss_start": steady_state_start_time}
        kwargs["sss_start"] = steady_state_start_time
        return result

    def _create_error_result(
        self, data_stream: DataStream, kwargs: dict, message: str
    ) -> DataStream:
        """Create an empty result with error message."""
        empty_df = data_stream.data.iloc[0:0].copy()
        result = DataStream(empty_df, history=data_stream.history)
        result.message = message
        result.trim_metadata = {"message": message}
        kwargs["message"] = message
        return result

    @abstractmethod
    def _detection_method(
        self, data: pd.DataFrame, column_name: str
    ) -> Optional[float]:
        """
        Detect the steady-state start time.
        Must be implemented by subclasses.

        Parameters
        ----------
        data : pd.DataFrame
            Preprocessed data
        column_name : str
            Name of the column to analyze

        Returns
        -------
        float or None
            The time at which steady state begins, or None if not found.
        """
        pass


class QuantileTrimStrategy(TrimStrategy):
    """Trim based on standard-deviation / robust MAD steady-state criteria."""

    def __init__(
        self,
        window_size: int = 10,
        start_time: float = 0.0,
        robust: bool = True,
    ):
        super().__init__(
            window_size=window_size,
            start_time=start_time,
            robust=robust,
        )

    @property
    def method_name(self) -> str:
        return "std"

    def _detection_method(
        self,
        data: pd.DataFrame,
        column_name: str,
    ) -> Optional[float]:
        """
        Identify the earliest time point at which the signal satisfies the
        standard-deviation-based steady-state criterion.

        Parameters
        ----------
        data : pd.DataFrame
            Preprocessed subset of the original data stream. The DataFrame must
            contain a ``time`` column and the signal column specified by
            ``column_name``.
        column_name : str
            Name of the signal column to analyze.
        window_size : int
            Minimum number of samples required before steady-state detection is
            attempted.
        robust : bool
            If True, use the updated robust median/MAD z-score criterion.
            If False, use the classical mean/std 68-95-99 standard-deviation rule.

        Returns
        -------
        float or None
            The earliest time value at which the signal is classified as steady
            state. Returns None if no steady-state start time is detected.
        """

        # column_name must be a plain string; a list/sequence is not supported and
        # would produce multi-dimensional arrays that cannot be analysed here.
        if not isinstance(column_name, str):
            return None

        window_size = self.window_size
        robust = self.robust

        time_vals = data["time"].values
        x = data[column_name].values

        if len(x) < window_size:
            return None

        # Updated robust thresholds from the newer DataStream.find_steady_state_std()
        z1, p1 = 2.5, 0.95
        z2, p2 = 4.0, 0.99
        eps_floor = 1e-12

        for i in range(len(x) - window_size + 1):
            rem = x[i:]

            if robust:
                # Robust path: median + MAD z-score criterion
                med = np.median(rem)
                s = 1.4826 * _mad(rem)

                if not np.isfinite(s) or s <= eps_floor:
                    s = np.std(rem, ddof=1) if rem.size > 1 else 0.0
                    if s <= eps_floor:
                        # Data in this window is constant (zero variance) —
                        # trivially at steady state.
                        return time_vals[i]

                z = np.abs(rem - med) / s

                if (np.mean(z <= z1) >= p1) and (np.mean(z <= z2) >= p2):
                    return time_vals[i]

            else:
                # Classical path: original 68/95/99 normal-style rule
                center = np.mean(rem)
                scale = np.std(rem)

                if not np.isfinite(scale) or scale <= eps_floor:
                    continue

                within_1 = np.mean(np.abs(rem - center) <= scale)
                within_2 = np.mean(np.abs(rem - center) <= 2 * scale)
                within_3 = np.mean(np.abs(rem - center) <= 3 * scale)

                if within_1 >= 0.68 and within_2 >= 0.95 and within_3 >= 0.99:
                    return time_vals[i]

        return None


class NoiseThresholdTrimStrategy(TrimStrategy):
    """Trim using rolling standard deviation on normalized data."""

    def __init__(
        self,
        window_size: int = 10,
        start_time: float = 0.0,
        threshold: Optional[float] = None,
        robust: bool = True,
    ):
        super().__init__(
            window_size=window_size,
            start_time=start_time,
            threshold=threshold,
            robust=robust,
        )

    def apply(self, data_stream: DataStream, column_name: str, **kwargs):
        # Stationarity check
        if not self._check_stationary(data_stream, column_name):
            return self._create_error_result(
                data_stream,
                kwargs,
                f"Column '{column_name}' is not stationary. "
                "Steady-state trimming requires stationary data.",
            )

        # Now threshold validation
        if self.threshold is None:
            return self._create_error_result(
                data_stream,
                kwargs,
                "Threshold must be specified for the 'threshold' trim strategy.",
            )

        # Stationarity already verified above — tell the base template to skip it.
        return super().apply(
            data_stream, column_name, _stationary_checked=True, **kwargs
        )

    @property
    def method_name(self) -> str:
        return "threshold"

    def _detection_method(
        self,
        data: pd.DataFrame,
        column_name: str,
    ) -> Optional[float]:
        """
        Detect the earliest steady-state start time using a rolling standard
        deviation threshold on normalized data.

        Parameters
        ----------
        data : pd.DataFrame
            Preprocessed subset of the original data stream. The DataFrame must
            contain a ``time`` column and the signal column specified by
            ``column_name``.
        column_name : str
            Name of the signal column to analyze.
        window_size : int
            Number of samples used in the rolling standard deviation calculation.
        threshold : float
            Rolling standard deviation threshold. The first time point where the
            normalized signal's rolling standard deviation falls below this value
            is classified as the steady-state start time.

        Returns
        -------
        float or None
            The earliest time value at which the rolling standard deviation is
            below ``threshold``. Returns None if no steady-state start time is
            detected.
        """
        window_size = self.window_size
        threshold = self.threshold

        normalized_data = DataStream.normalize_data(data.copy())
        time_series = normalized_data[["time", column_name]]

        if len(time_series) < window_size:
            return None

        rolling_std = time_series[column_name].rolling(window=window_size).std()
        common_idx = time_series.index.intersection(rolling_std.index)
        steady_state = time_series.loc[common_idx, "time"][
            rolling_std.loc[common_idx] < threshold
        ]

        if not steady_state.empty:
            return steady_state.iloc[0]

        return None


class RollingVarianceThresholdTrimStrategy(TrimStrategy):
    """Detect steady-state when the rolling spread falls below a threshold.

    Note: despite the historical name ("variance"), the criterion uses the
    rolling **standard deviation** (``.std()``) compared against
    ``threshold * mean(rolling_std)``. The name is retained for backward
    compatibility (``build_trim_strategy("rolling_variance")``).
    """

    def __init__(
        self,
        window_size: int = 50,
        start_time: float = 0.0,
        robust: bool = True,
        threshold: Optional[float] = 0.1,
    ):
        super().__init__(
            window_size=window_size,
            start_time=start_time,
            robust=robust,
            threshold=threshold,
        )

    @property
    def method_name(self) -> str:
        return "rolling_variance"

    def _detection_method(
        self, data: pd.DataFrame, column_name: str
    ) -> Optional[float]:
        """
        Detect the earliest steady-state start time using a rolling standard
        deviation threshold expressed as a fraction of the mean rolling standard
        deviation.

        Parameters
        ----------
        data : pd.DataFrame
            Preprocessed subset of the original data stream. The DataFrame must
            contain a ``time`` column and the signal column specified by
            ``column_name``.
        column_name : str
            Name of the signal column to analyze.
        window_size : int
            Number of samples used in the rolling standard deviation calculation.
        threshold : float
            Fraction of the mean rolling standard deviation used as the cutoff.
            The cutoff is computed as:

                mean(rolling_std) * threshold

        Returns
        -------
        float or None
            The earliest time value at which the rolling standard deviation falls
            below the computed cutoff. Returns None if no steady-state start time
            is detected.
    """
        window_size = self.window_size
        threshold = self.threshold

        ts = data[["time", column_name]].dropna()
        time_values = ts["time"]
        signal_values = ts[column_name]
        rolling_variance = signal_values.rolling(window=window_size).std()
        threshold_val = rolling_variance.mean() * threshold
        steady_state_index = np.where(rolling_variance < threshold_val)[0]

        if len(steady_state_index) > 0:
            return time_values.iloc[steady_state_index[0]]

        return None


#: Default hyperparameters of the ``mean_variation`` start-of-SSS detection.
#: Single source of truth shared by :class:`MeanVariationTrimStrategy` and
#: :class:`~quends.workflow.robust_workflow.RobustWorkflow`, so the two always
#: use the same defaults. Read-only; pass keyword arguments to override.
MEAN_VARIATION_DEFAULTS = MappingProxyType(
    {
        "verbosity": 0,
        "decor_multiplier": 6.0,
        "std_dev_frac": 0.1,
        "fudge_fac": 0.1,
        "smoothing_window_correction": 0.5,
        "final_smoothing_window": 10,
    }
)


class MeanVariationTrimStrategy(TrimStrategy):
    """
    Trim using Statistical Steady State (SSS) detection.

    The signal is smoothed with a rolling mean whose window is a multiple of the
    decorrelation time (``tau_int``, in number of samples). The start of SSS is
    the first point after which the smoothed signal stays within a tolerance of
    the mean of the remaining smoothed signal.

    The defaults are taken from :data:`MEAN_VARIATION_DEFAULTS`, which
    :class:`~quends.workflow.robust_workflow.RobustWorkflow` also uses. Passing
    ``None`` for a parameter selects its default.

    Parameters
    ----------
    verbosity : int, optional
        Level of print/plot output. ``> 0`` prints diagnostics; ``> 1`` also
        plots the autocorrelation function and intermediate signals.
        Default is 0.
    decor_multiplier : float, optional
        Multiplier applied to the decorrelation time to get the smoothing
        window size. The window is capped at the signal length and is at least
        3 points. Default is 6.0.
    std_dev_frac : float, optional
        Fraction of the std dev of the remaining signal used as tolerance.
        Default is 0.1.
    fudge_fac : float, optional
        Fraction of the initial mean of the smoothed signal added to the std
        dev when computing the tolerance, to keep it from going to zero.
        Default is 0.1.
    smoothing_window_correction : float, optional
        Fraction of the smoothing window to move the SSS start back, to account
        for the lag of the rolling mean. Default is 0.5.
    final_smoothing_window : int, optional
        Window used to smooth the std dev and deviation curves so they do not go
        to zero at the end of the signal. Default is 10.
    """

    def __init__(
        self,
        *,
        verbosity=None,
        decor_multiplier=None,
        std_dev_frac=None,
        fudge_fac=None,
        smoothing_window_correction=None,
        final_smoothing_window=None,
    ):
        super().__init__(window_size=0, start_time=0.0)
        given = {
            "verbosity": verbosity,
            "decor_multiplier": decor_multiplier,
            "std_dev_frac": std_dev_frac,
            "fudge_fac": fudge_fac,
            "smoothing_window_correction": smoothing_window_correction,
            "final_smoothing_window": final_smoothing_window,
        }
        for name, value in given.items():
            setattr(
                self,
                name,
                value if value is not None else MEAN_VARIATION_DEFAULTS[name],
            )

    @property
    def method_name(self) -> str:
        # Factory/label name (matches build_trim_strategy("mean_variation")).
        # The detected steady-state time is still recorded under the
        # trim_metadata key "sss_start".
        return "mean_variation"

    def _detection_method(
        self, data: pd.DataFrame, column_name: str
    ) -> Optional[float]:
        """Not used - SSS overrides apply() entirely."""
        raise NotImplementedError(
            "MeanVariationTrimStrategy overrides apply() and doesn't use _detection_method"
        )

    def apply(
        self, data_stream: DataStream, column_name: str, **kwargs: Any
    ) -> DataStream:
        """
        Identify and trim the signal to the start of the Statistical Steady State (SSS)

        Parameters
        ----------
        data_stream : DataStream
            The data stream to analyze. Time points are assumed to be equally
            spaced.
        column_name : str
            The name of the column in ``data_stream.data`` to analyze for
            steady state.

        Returns
        -------
        DataStream
            A new DataStream object containing the DataFrame trimmed to the SSS start.
            Returns an empty DataFrame if no SSS is identified.
        """
        # Lazy import: matplotlib is only needed when verbosity > 1 (plotting mode).
        if self.verbosity > 1:
            import matplotlib
            from matplotlib import pyplot as plt

            def _show_plot_if_interactive():
                """Show a figure unless the current backend is non-interactive."""
                backend = matplotlib.get_backend().lower()
                if "agg" in backend:
                    show_plot = False
                else:
                    show_plot = True
                if show_plot:
                    plt.show()
                

        # Get the decorrelation length (in number of points)
        # Note: this approach assumes signal points are spaced equally in time
        n_pts = len(data_stream.data)

        # Use DataStream function to compute decorrelation time (in number of points)
        decor_time = data_stream.compute_decorrelation_time(column_name)["results"][
            column_name
        ]

        # plot the autocorrelation function over 1.5 times the decorrelation time
        if self.verbosity > 1:
            acf_signal = data_stream.data[column_name].dropna().values
            # cap at the signal length (acf requires nlags <= n_valid - 1)
            n_lags_plot = max(
                1, min(int(np.ceil(1.5 * decor_time)), len(acf_signal) - 1)
            )
            acf_vals = ststls.acf(acf_signal, nlags=n_lags_plot)
            plt.figure(figsize=(10, 6))
            plt.stem(range(len(acf_vals)), acf_vals, label="Autocorrelation")
            plt.axvline(
                x=decor_time,
                color="r",
                linestyle="--",
                label=f"Decorrelation time ({decor_time:.2f})",
            )
            plt.xlabel("Lag")
            plt.ylabel("Autocorrelation")
            plt.title("Autocorrelation Function")
            plt.legend()
            plt.grid()
            _show_plot_if_interactive()
            plt.close()

        # Set smoothing window as multiple of decorrelation length, but not more
        # than the signal length
        smoothing_index = min(int(self.decor_multiplier * decor_time), n_pts)

        if self.verbosity > 0:
            print(
                f"stats decorrelation time {decor_time:.2f} gives smoothing window of {smoothing_index} points."
            )

        # Smooth signal with rolling mean over window size based on decorrelation
        # length: at least 3 points in window, but never more than the signal length
        rolling_window = min(max(3, smoothing_index), n_pts)
        col_smoothed = (
            data_stream.data[column_name].rolling(window=rolling_window).mean()
        )  # get smoothed column as Series
        col_sm_flld = (
            col_smoothed.bfill()
        )  # fill initial NaNs with first valid value
        # create new DataFrame with time and smoothed flux
        df_smoothed = pd.DataFrame(
            {"time": data_stream.data["time"], column_name: col_sm_flld}
        )

        # Compute std dev of original signal from current location till end of signal
        std_dev_till_end = np.empty((n_pts,), dtype=float)
        for i in range(n_pts):
            std_dev_till_end[i] = np.std(data_stream.data[column_name].iloc[i:])
        # turn this into a pandas series with same index as col_smoothed
        std_dev_till_end_series = pd.Series(
            std_dev_till_end, index=data_stream.data.index
        )
        # Smooth this std dev to avoid it going to zero at end of signal
        std_dev_smoothed = std_dev_till_end_series.rolling(
            window=self.final_smoothing_window
        ).mean()
        # Fill initial NaNs with the first valid smoothed std dev value
        std_dev_sm_flld = std_dev_smoothed.bfill()

        df_std_dev = pd.DataFrame(
            {
                "time": data_stream.data["time"],
                f"{column_name}_std_till_end": std_dev_sm_flld,
            }
        )

        # start time of smoothed signal
        smoothed_start_time = df_smoothed["time"].iloc[rolling_window - 1]

        # plot smoothed signal and related quantities
        if self.verbosity > 1:
            plt.figure(figsize=(10, 6))
            plt.plot(
                data_stream.data["time"],
                data_stream.data[column_name],
                label="Original Signal",
                alpha=0.5,
            )
            plt.plot(
                df_smoothed["time"],
                df_smoothed[column_name],
                label="Smoothed Signal",
                color="orange",
            )
            plt.plot(
                df_std_dev["time"],
                df_std_dev[column_name + "_std_till_end"],
                label="Smoothed Std Dev Till End",
                color="green",
            )
            plt.axvline(
                x=smoothed_start_time,
                color="g",
                linestyle="--",
                label="First smoothed point",
            )
            plt.xlabel("Time")
            plt.ylabel(column_name)
            plt.title("Original and Smoothed Signal")
            plt.legend()
            plt.grid()
            _show_plot_if_interactive()
            plt.close()

        if self.verbosity > 0:
            print("Getting start of SSS based on smoothed signal:")

        # Get start of SSS based on where the value of the qoi in the smoothed signal
        # is close to the mean of the remaining signal.

        # At each location, compute the mean of the remaining smoothed signal
        n_pts_smoothed = len(df_smoothed)
        mean_vals = np.empty((n_pts_smoothed,), dtype=float)

        for i in range(n_pts_smoothed):
            mean_vals[i] = np.mean(df_smoothed[column_name].iloc[i:])

        # Check where the current value of the smoothed signal is within tol_fac of the mean of the remaining signal
        deviation_arr = np.abs(df_smoothed[column_name] - mean_vals)

        # turn this into a pandas series with same index as col_smoothed
        deviation_series = pd.Series(
            deviation_arr, index=data_stream.data.index
        )
        # smooth this so the deviation does not go to zero at end of signal by construction
        deviation_smoothed = deviation_series.rolling(
            window=self.final_smoothing_window
        ).mean()
        # Fill initial NaNs with the first valid smoothed std dev value
        deviation_sm_flld = deviation_smoothed.bfill()
        # Build a dataframe for the deviation
        deviation = pd.DataFrame(
            {
                "time": data_stream.data["time"],
                column_name + "_deviation": deviation_sm_flld,
            }
        )

        # Compute tolerance on variation in the mean of the smoothed signal as
        # stdv_frac * (std dev till end + a fudge factor * mean value at start of smoothed signal)
        # fudge factor is for in case there is no noise (and to guard against the tolerance
        # factor going to zero when std dev gets very small at end of signal)
        tol_fac = self.std_dev_frac * (
            df_std_dev[column_name + "_std_till_end"]
            + self.fudge_fac * abs(mean_vals[0])
        )

        # Get tolerance as tol_fac * means, but only if mean magnitude of signal is not less than 1
        overall_mean = np.mean(np.abs(mean_vals))
        if overall_mean >= 1.0:
            # Compute tolerance as tol_fac * means
            tolerance = tol_fac * np.abs(mean_vals)
        else:
            tolerance = tol_fac

        within_tolerance_all = (
            deviation[column_name + "_deviation"] <= tolerance
        )
        # Only consider points after the smoothed signal has started
        within_tolerance = within_tolerance_all & (
            df_smoothed["time"] >= smoothed_start_time
        )
        # First index where we are within tolerance
        sss_index = np.where(within_tolerance)[0]

        # See if there is a segment where ALL remaining points are within tolerance
        crit_met_index = None
        if len(sss_index) > 0:
            # find the segment where ALL remaining points are within tolerance
            for idx in sss_index:
                if np.all(within_tolerance[idx:]):
                    crit_met_index = idx
                    break

        if crit_met_index is not None:  # We have a SSS segment
            # Time where criterion has been met
            criterion_time = df_smoothed["time"].iloc[crit_met_index]
            # Take into account that the signal at the point where the criterion has been met is a result
            # of averaging over the rolling window. So set the start of SSS near the start of the rolling window
            # but not all the way at the beginning of the rolling window as there is usually still some transient.
            true_sss_start_index = max(
                0,
                int(
                    crit_met_index
                    - self.smoothing_window_correction * rolling_window
                ),
            )
            sss_start_time = df_smoothed["time"].iloc[true_sss_start_index]

            if self.verbosity > 0:
                print(f"Index where criterion is met: {crit_met_index}")
                print(f"Rolling window: {rolling_window}")
                print(f"time where criterion is met: {criterion_time:.2f}")
                print(
                    f"time at start of SSS (adjusted for rolling window): {sss_start_time:.2f}"
                )

            # Plot deviation and tolerance vs. time
            if self.verbosity > 1:
                plt.figure(figsize=(10, 6))
                plt.plot(
                    df_smoothed["time"],
                    deviation[column_name + "_deviation"],
                    label="Deviation",
                    color="blue",
                )
                plt.plot(
                    df_smoothed["time"],
                    tolerance,
                    label="Tolerance",
                    color="orange",
                )
                plt.axvline(
                    x=criterion_time,
                    color="g",
                    linestyle="--",
                    label="Small Change Criterion Met",
                )
                plt.axvline(
                    x=sss_start_time,
                    color="r",
                    linestyle="--",
                    label="Start SSS",
                )
                plt.xlabel("Time")
                plt.ylabel("Value")
                plt.title("Deviation and Tolerance vs. Time")
                plt.legend()
                plt.grid()
                _show_plot_if_interactive()
                plt.close()

            # Trim the original data frame to start at this location minus the smoothing window
            trimmed_df = data_stream.data[
                data_stream.data["time"] >= sss_start_time
            ]
            # Reset the index so it starts at 0
            trimmed_df = trimmed_df.reset_index(drop=True)
            # Create new data stream from trimmed data frame
            trimmed_stream = DataStream(trimmed_df, history=data_stream.history)
            trimmed_stream.trim_metadata = {"sss_start": sss_start_time}

        else:
            if self.verbosity > 0:
                print(
                    "No SSS found based on behavior of mean of smoothed signal."
                )
            empty_df = data_stream.data.iloc[0:0].copy()
            trimmed_stream = DataStream(
                empty_df, history=data_stream.history
            )  # empty DataStream — no SSS found
            trimmed_stream.message = "Steady-state start time could not be determined."
            trimmed_stream.trim_metadata = {"message": trimmed_stream.message}

            # Plot deviation and tolerance vs. time
            if self.verbosity > 1:
                plt.figure(figsize=(10, 6))
                plt.plot(
                    df_smoothed["time"],
                    deviation[column_name + "_deviation"],
                    label="Deviation",
                    color="blue",
                )
                plt.plot(
                    df_smoothed["time"],
                    tolerance,
                    label="Tolerance",
                    color="orange",
                )
                plt.xlabel("Time")
                plt.ylabel("Value")
                plt.title("Deviation and Tolerance vs. Time")
                plt.legend()
                plt.grid()
                _show_plot_if_interactive()
                plt.close()

        return trimmed_stream


class SelfConsistentTrimStrategy(TrimStrategy):
    """
    Trim using self-consistent block comparison:
    find the earliest time where consecutive non-overlapping blocks of size W
    agree in both mean and spread (within relative tolerances).

    Parameters
    ----------
    window_size : int
        Block size W.
    robust : bool
        Use median + MAD (scaled) vs mean + std.
    rel_tol_mu : float
        Relative tolerance for mean comparison across blocks.
    rel_tol_sigma : float
        Relative tolerance for spread comparison across blocks.
    """

    def __init__(
        self,
        window_size: int = 10,
        start_time: float = 0.0,
        robust: bool = True,
        rel_tol_mu: float = 0.1,
        rel_tol_sigma: float = 0.05,
    ):
        super().__init__(
            window_size=window_size,
            start_time=start_time,
            robust=robust,
            rel_tol_mu=rel_tol_mu,
            rel_tol_sigma=rel_tol_sigma,
        )

    @property
    def method_name(self) -> str:
        return "self_consistent"

    def _detection_method(
        self, data: pd.DataFrame, column_name: str
    ) -> Optional[float]:
        if data is None or data.empty:
            return None
        if "time" not in data.columns or column_name not in data.columns:
            return None

        t = data["time"].to_numpy(dtype=float)
        x = data[column_name].to_numpy(dtype=float)
        W = int(self.window_size)
        if W < 1:
            return None
        n = x.size
        if n < 2 * W:
            return None

        robust = self.robust
        rel_tol_mu = self.rel_tol_mu
        rel_tol_sigma = self.rel_tol_sigma
        eps_floor = 1e-12

        def block_mu_sigma(arr):
            arr = np.asarray(arr, dtype=float)
            if arr.size == 0:
                return np.nan, np.nan
            if robust:
                mu = float(np.median(arr))
                s = 1.4826 * float(_mad(arr, center=mu))
                if not np.isfinite(s) or s <= 0:
                    s = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
            else:
                mu = float(np.mean(arr))
                s = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
            return mu if np.isfinite(mu) else np.nan, (
                s if np.isfinite(s) else np.nan
            )

        best_time = None
        for i in range(W):
            m = (n - i) // W
            if m < 2:
                continue
            mus = np.empty(m, dtype=float)
            sigs = np.empty(m, dtype=float)
            starts = np.empty(m, dtype=int)
            for k in range(m):
                a = i + k * W
                mus[k], sigs[k] = block_mu_sigma(x[a : a + W])
                starts[k] = a

            for k0 in range(m - 1):
                ok = True
                for k in range(k0, m - 1):
                    muA, muB, sA, sB = mus[k], mus[k + 1], sigs[k], sigs[k + 1]
                    if not all(np.isfinite(v) for v in (muA, muB, sA, sB)):
                        ok = False
                        break
                    if abs(muA - muB) > max(
                        eps_floor, rel_tol_mu * max(eps_floor, abs(muB))
                    ):
                        ok = False
                        break
                    if abs(sA - sB) > max(
                        eps_floor, rel_tol_sigma * max(eps_floor, abs(sB))
                    ):
                        ok = False
                        break
                if ok:
                    candidate = float(t[int(starts[k0])])
                    if best_time is None or candidate < best_time:
                        best_time = candidate
                    break

        return best_time


class IQRTrimStrategy(TrimStrategy):
    """
    Trim using IQR-based steady-state detection:
    IQR(remaining) <= threshold * abs(median(remaining)).

    Parameters
    ----------
    window_size : int
        Minimum samples before evaluating (used for loop start only).
    threshold : float
        Fraction of abs(median) that IQR must fall below.
    """

    def __init__(
        self,
        window_size: int = 10,
        start_time: float = 0.0,
        threshold: float = 0.05,
    ):
        super().__init__(
            window_size=window_size,
            start_time=start_time,
            threshold=threshold,
        )

    @property
    def method_name(self) -> str:
        return "iqr"

    def _detection_method(
        self, data: pd.DataFrame, column_name: str
    ) -> Optional[float]:
        time_vals = data["time"].values
        x = data[column_name].values
        eps_floor = 1e-12
        W = int(self.window_size)
        threshold = float(self.threshold)

        for i in range(len(x) - W + 1):
            rem = x[i:]
            q25, q75 = np.percentile(rem, [25, 75])
            iqr = q75 - q25
            med = np.median(rem)
            scale_ref = max(eps_floor, abs(med))
            if iqr <= threshold * scale_ref:
                return time_vals[i]
        return None


StandardDeviationTrimStrategy = QuantileTrimStrategy
ThresholdTrimStrategy = NoiseThresholdTrimStrategy
RollingVarianceTrimStrategy = RollingVarianceThresholdTrimStrategy
SSSStartTrimStrategy = MeanVariationTrimStrategy


#: Keywords consumed by the steady-state trim *adapter* itself. Anything else a
#: caller passes alongside a steady-state ``method`` is forwarded to the detector.
_STEADY_STATE_STRATEGY_KEYS = frozenset(
    {
        "checks",
        "validation_kwargs",
        "detector_kwargs",
        "require_stationary",
        "drop_leading_nonpositive",
    }
)


def _resolve_steady_state_method(method: str) -> Optional[str]:
    """Return the detector *method* names, or ``None`` if it names no detector.

    The mapping is read from :mod:`quends.steady_state.api` (``METHODS`` plus
    ``METHOD_ALIASES``) rather than duplicated here, so ``DataStream.trim`` and
    ``DataStream.detect_steady_state`` accept exactly the same method names.
    The import is deferred so classical trims never pull in the detector stack.
    """
    try:
        from quends.steady_state.api import METHOD_ALIASES, METHODS
    except ImportError:  # pragma: no cover - subpackage always ships with quends
        return None
    detector = METHOD_ALIASES.get(method, method)
    return detector if detector in METHODS else None


def _steady_state_method_names() -> tuple:
    """Method strings that select a steady-state detector (for error messages)."""
    try:
        from quends.steady_state.api import METHOD_ALIASES, METHODS
    except ImportError:  # pragma: no cover
        return ()
    return tuple(sorted(set(METHODS) | set(METHOD_ALIASES)))


def _build_steady_state_trim_strategy(
    detector: str,
    window_size: Optional[int],
    start_time: Optional[float],
    kwargs: dict,
) -> TrimStrategy:
    """Instantiate the steady-state strategy (imported lazily: it depends on this module).

    *kwargs* is split in two: the keys in :data:`_STEADY_STATE_STRATEGY_KEYS` go
    to the adapter, everything else is merged into ``detector_kwargs`` so that
    detector options can be written flat (``cost="gaussian"``) instead of nested.
    """
    from quends.steady_state.trim_strategy import DynamicProgrammingTrimStrategy

    options = {
        k: kwargs.pop(k) for k in list(kwargs) if k in _STEADY_STATE_STRATEGY_KEYS
    }
    # Legacy spelling: ``trim(method="dp", detector="mser")`` still picks the detector.
    detector = kwargs.pop("detector", detector)
    detector_kwargs = dict(options.pop("detector_kwargs", None) or {})
    detector_kwargs.update(kwargs)  # flat keywords win over the nested dict
    return DynamicProgrammingTrimStrategy(
        window_size=window_size,
        start_time=start_time,
        detector=detector,
        detector_kwargs=detector_kwargs,
        **options,
    )


# Backwards-compatible alias for the pre-unification private helper.
_build_dp_trim_strategy = _build_steady_state_trim_strategy


def build_trim_strategy(
    method: str = "std",
    window_size: Optional[int] = None,
    start_time: float = 0.0,
    threshold: Optional[float] = None,
    robust: bool = True,
    **kwargs: Any,
) -> TrimStrategy:
    """
    Factory: map a method string to a configured :class:`TrimStrategy` instance.

    This is the **single canonical source of truth** for the method-string →
    strategy-class mapping.  All convenience wrappers (``DataStream.trim``,
    ``Ensemble.trim``, ``Plotter._trim_datastream``) delegate here so the
    mapping never drifts apart.

    Parameters
    ----------
    method : str
        Either a *classical* strategy — ``"std"``, ``"threshold"``,
        ``"rolling_variance"``, ``"self_consistent"``, ``"iqr"``,
        ``"mean_variation"`` (alias ``"sss_start"``) — or a
        :mod:`quends.steady_state` *detector*: ``"suffix"``, ``"dp"`` (aliases
        ``"dynamic_programming"``, ``"segmentation"``), ``"terminal_dp"``
        (alias ``"terminal"``) or ``"mser"``.  The detector names are exactly
        those accepted by :meth:`DataStream.detect_steady_state`.
    window_size : int, optional
        Block / window size passed to the strategy.  ``None`` means the
        strategy default: 10 for the classical strategies, ``"auto"``
        (``round(tau_int)``) for the ``"suffix"`` detector's block width.
    start_time : float
        Ignore data before this time.
    threshold : float or None
        Required for ``"threshold"``; optional for ``"rolling_variance"``
        (default 0.1) and ``"iqr"`` (default 0.05).  Unused by the detectors.
    robust : bool
        Use median/MAD instead of mean/std where applicable.  Unused by the
        detectors.
    **kwargs
        For a classical *method*, extra attributes set on the strategy
        instance.  For a detector *method*, the adapter options ``checks``,
        ``validation_kwargs``, ``require_stationary`` and
        ``drop_leading_nonpositive``; every remaining keyword
        (``cost``, ``penalty``, ``objective``, ``n_blocks``, ``step``,
        ``min_segment_size``, ``min_index`` …) is forwarded to the detector.
        The legacy ``detector=`` / ``detector_kwargs=`` spelling is still
        accepted; ``detector=`` overrides the detector implied by *method*,
        and flat keywords override same-named entries of ``detector_kwargs``.

    Returns
    -------
    TrimStrategy

    Raises
    ------
    ValueError
        If *method* is not one of the recognised strings.

    Examples
    --------
    >>> strategy = build_trim_strategy("std", window_size=20)
    >>> op = TrimDataStreamOperation(strategy)
    >>> trimmed = op(ds, column_name="Q")
    >>> dp = build_trim_strategy("dp", cost="gaussian", penalty="bic_tau", step=4)
    """
    classical_window = 10 if window_size is None else window_size
    _map = {
        "std": lambda: QuantileTrimStrategy(
            window_size=classical_window,
            start_time=start_time,
            robust=robust,
        ),
        "threshold": lambda: NoiseThresholdTrimStrategy(
            window_size=classical_window,
            start_time=start_time,
            threshold=threshold,
            robust=robust,
        ),
        "rolling_variance": lambda: RollingVarianceThresholdTrimStrategy(
            window_size=classical_window,
            start_time=start_time,
            threshold=threshold if threshold is not None else 0.1,
        ),
        "self_consistent": lambda: SelfConsistentTrimStrategy(
            window_size=classical_window,
            start_time=start_time,
            robust=robust,
        ),
        "iqr": lambda: IQRTrimStrategy(
            window_size=classical_window,
            start_time=start_time,
            threshold=threshold if threshold is not None else 0.05,
        ),
        # Statistical-Steady-State (autocorrelation-based) detector. It manages
        # its own windowing, so window_size/start_time/threshold are not used.
        "mean_variation": lambda: MeanVariationTrimStrategy(),
        "sss_start": lambda: MeanVariationTrimStrategy(),  # alias
    }
    if method in _map:
        strategy = _map[method]()
        for key, value in kwargs.items():
            setattr(strategy, key, value)
        return strategy

    # Steady-state detectors (:mod:`quends.steady_state`). ``threshold`` and
    # ``robust`` do not apply; detector options travel in **kwargs.
    detector = _resolve_steady_state_method(method)
    if detector is not None:
        return _build_steady_state_trim_strategy(
            detector, window_size, start_time, kwargs
        )

    valid = sorted(set(_map) | set(_steady_state_method_names()))
    raise ValueError(f"Unknown trim method '{method}'. Valid choices: {valid}")


class TrimDataStreamOperation(DataStreamOperation):
    """
    Operation that applies a TrimStrategy to a DataStream.
    """

    def __init__(
        self, strategy: TrimStrategy, operation_name: str = "trim"
    ) -> None:
        super().__init__(
            operation_name=operation_name,
            strategy=type(strategy).__name__,
        )
        self._strategy = strategy

    @property
    def strategy(self) -> TrimStrategy:
        return self._strategy

    # Override to skip base history
    def __call__(self, data_stream: DataStream, **kwargs: Any) -> DataStream:
        return self._apply(data_stream, **kwargs)

    def _apply(self, data_stream: DataStream, **kwargs: Any) -> DataStream:
        """Apply the strategy and build history."""
        column_name = kwargs.get("column_name")

        # Build base parameters that all strategies share
        options = {
            "column_name": column_name,
            "window_size": self._strategy.window_size,
            "start_time": self._strategy.start_time,
            "method": self._strategy.method_name,
        }

        # Add strategy-specific parameters
        if hasattr(self._strategy, "robust"):
            options["robust"] = self._strategy.robust
        if hasattr(self._strategy, "threshold"):
            options["threshold"] = self._strategy.threshold

        # Apply strategy
        result = self._strategy.apply(data_stream, **kwargs)

        # Strategy may attach an error message to the result
        if hasattr(result, "message"):
            options["message"] = result.message
        if hasattr(result, "trim_metadata"):
            options.update(result.trim_metadata)

        # Record history using proper DataStreamHistoryEntry objects so that
        # result.history.entries() continues to work after trimming.
        from .history import DataStreamHistory

        new_history = DataStreamHistory()
        # Carry forward any existing history from the source DataStream.
        # Guard against MagicMock/test fixtures that set history to a plain list.
        source_history = getattr(data_stream, "history", None)
        if isinstance(source_history, DataStreamHistory):
            for entry in source_history.entries():
                new_history.append(entry)
        new_history.append(
            DataStreamHistoryEntry(
                operation_name="is_stationary",
                parameters={"columns": column_name},
            )
        )
        new_history.append(
            DataStreamHistoryEntry(
                operation_name="trim",
                parameters=to_native_types(options),
            )
        )
        result._history = new_history

        return result
