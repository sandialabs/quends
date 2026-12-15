"""Segment cost functions for global segmentation.

A *segment cost* ``C(a, b)`` measures how badly the observations
``y[a], ..., y[b-1]`` (half-open ``[a, b)``) are described by a single
homogeneous model. Dynamic programming (:mod:`.dynamic_programming`) minimises
the sum of segment costs over a partition, so the cost defines what
"homogeneous" means.

Two families are implemented:

* **Sum-of-squares scale** (``cost_scale == "sse"``): :class:`L2Cost`,
  :class:`LinearTrendCost`, :class:`PolynomialTrendCost`, :class:`HuberCost`.
  Their raw values are residual sums of squares (or a robust analogue).
* **Negative log-likelihood scale** (``cost_scale == "neg2loglik"``):
  :class:`GaussianCost`, :class:`ARCost`, :class:`TrendARCost`, and any
  SSE-scale cost built with
  ``loglik=True``, which returns ``n * log(RSS / n + eps)`` — the Gaussian
  profile likelihood up to an additive constant.

The distinction matters for model-selection penalties. BIC-type penalties are
defined on the ``-2 log L`` scale; applying them to an SSE-scale cost requires
a noise-variance factor, which :meth:`SegmentCost.noise_variance` supplies
explicitly (see :mod:`.dynamic_programming`). Nothing here converts scales
silently.

Every cost validates segment bounds and returns ``numpy.inf`` for segments
shorter than its ``min_size``; it never raises for an *admissible* but
degenerate segment (e.g. constant values), so the DP can always proceed.
"""

from __future__ import annotations

import math
import warnings
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import numpy as np

# ``ARCost`` needs at least this many rows more than unknowns to be identified.
_AR_EXTRA_ROWS = 3


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _validate_series(y) -> np.ndarray:
    arr = np.asarray(y, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"Segment costs require a 1-D series; got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError("Segment costs require a non-empty series.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(
            "Series contains NaN or inf. Drop or impute non-finite values before "
            "segmentation; costs do not skip them silently."
        )
    return arr


def _prefix(a: np.ndarray) -> np.ndarray:
    """Cumulative sum with a leading zero, so ``P[b] - P[a]`` sums ``a[a:b]``."""
    out = np.empty(a.size + 1, dtype=float)
    out[0] = 0.0
    np.cumsum(a, out=out[1:])
    return out


def robust_noise_variance(y, *, lag: Optional[int] = None) -> float:
    """Robust estimate of the *marginal* noise variance about a local level.

    Uses the median absolute deviation of lag-``L`` differences,
    ``sigma^2 = (1.4826 * MAD(y_t - y_{t-L}))^2 / 2``, because
    ``Var(y_t - y_{t-L}) = 2 sigma^2 (1 - rho_L)``.

    The classical choice ``L = 1`` estimates ``sigma^2 (1 - rho_1)``, which is far
    too small for positively autocorrelated noise (AR(1) with ``phi = 0.6``:
    0.4x the true variance; ``phi = 0.9``: about 0.1x). That made SSE-scale
    penalties too weak and over-segmented stationary records. Here ``L`` is
    beyond the correlation time: ``L = ceil(2 * tau_int)`` with ``tau_int``
    estimated on the tail of the record, which leaves ``rho_L`` at about 2% for
    exponentially decaying correlation. Level shifts and trends still affect
    only a small fraction of the differences, which the MAD tolerates.

    Parameters
    ----------
    y : array-like
        1-D finite series.
    lag : int, optional
        Difference lag ``L``. ``None`` chooses it from ``tau_int`` as above
        (``1`` if ``tau_int`` cannot be estimated). ``lag=1`` reproduces the
        classical innovation-type estimate.

    Returns
    -------
    float
        Positive variance (a machine-epsilon floor for constant input).
    """
    arr = _validate_series(y)
    if arr.size < 2:
        return float(np.finfo(float).eps)
    if lag is None:
        lag = noise_variance_lag(arr)
    lag = int(lag)
    if lag < 1:
        raise ValueError(f"lag must be >= 1; got {lag}.")
    lag = min(lag, arr.size - 1)
    d = arr[lag:] - arr[:-lag]
    mad = float(np.median(np.abs(d - np.median(d))))
    sigma = 1.4826 * mad / math.sqrt(2.0)
    if sigma <= 0.0:
        # Fall back to the plain std of differences (still zero for constants).
        sigma = float(np.std(d)) / math.sqrt(2.0)
    return float(max(sigma * sigma, np.finfo(float).eps))


def noise_variance_lag(y) -> int:
    """Default difference lag for :func:`robust_noise_variance`: ``ceil(2 * tau_int)``.

    ``tau_int`` comes from the tail of the record (see
    :func:`~quends.steady_state.autocorrelation.estimate_autocorrelation_tail`);
    ``1`` when it cannot be estimated.
    """
    from .autocorrelation import estimate_autocorrelation_tail

    info = estimate_autocorrelation_tail(np.asarray(y, dtype=float))
    if not info.valid:
        return 1
    return int(max(1, math.ceil(2.0 * info.tau_int)))


# --------------------------------------------------------------------------- #
# abstract base
# --------------------------------------------------------------------------- #
class SegmentCost(ABC):
    """Abstract segment cost with the DP-facing interface.

    Subclasses must set the class attributes below and implement
    :meth:`_fit_impl` and :meth:`_cost_impl`. Bounds and ``min_size`` checks
    are handled here so implementations only see admissible segments.

    Attributes
    ----------
    name : str
        Registry key and label used in results.
    cost_scale : {"sse", "neg2loglik"}
        Scale the returned value lives on (see module docstring).
    n_params : int
        Free parameters per segment, used by model-selection penalties.
    min_size : int
        Smallest admissible segment length; shorter segments cost ``inf``.
    requires_time : bool
        Whether a time axis is used (trend costs) or ignored.
    handles_autocorrelation : bool
        ``True`` only for costs that model serial dependence (``ARCost``).
    """

    name: str = "abstract"
    cost_scale: str = "sse"
    n_params: int = 1
    min_size: int = 1
    requires_time: bool = False
    handles_autocorrelation: bool = False

    def __init__(self) -> None:
        self._y: Optional[np.ndarray] = None
        self._n: int = 0
        self._fitted = False

    # ---- public API --------------------------------------------------------
    def fit(self, y, time=None) -> "SegmentCost":
        """Precompute sufficient statistics for ``y`` (and ``time`` if used).

        Returns ``self`` so calls can be chained. Must be called before
        :meth:`cost`.
        """
        arr = _validate_series(y)
        t = None
        if time is not None:
            t = np.asarray(time, dtype=float)
            if t.shape != arr.shape:
                raise ValueError(
                    f"time has shape {t.shape} but y has shape {arr.shape}."
                )
            if not np.all(np.isfinite(t)):
                raise ValueError("time contains NaN or inf.")
        elif self.requires_time:
            t = np.arange(arr.size, dtype=float)
        self._y = arr
        self._n = int(arr.size)
        self._fit_impl(arr, t)
        self._fitted = True
        return self

    def cost(self, start: int, end: int) -> float:
        """Cost of the half-open segment ``[start, end)``.

        Returns ``inf`` when ``end - start < min_size``. Raises ``IndexError``
        for bounds outside ``[0, n]`` and ``ValueError`` if not fitted.
        """
        self._check_bounds(start, end)
        if end - start < self.min_size:
            return math.inf
        return float(self._cost_impl(int(start), int(end)))

    def cost_batch(self, starts, end: int) -> np.ndarray:
        """Vectorised ``cost(s, end)`` for every ``s`` in ``starts``.

        The default loops over :meth:`cost`; prefix-sum costs override it.
        """
        starts = np.asarray(starts, dtype=int)
        return np.array([self.cost(int(s), end) for s in starts], dtype=float)

    def noise_variance(self) -> float:
        """Variance factor that maps a ``-2 log L`` penalty onto this cost's scale.

        ``1.0`` for likelihood-scale costs; a robust *marginal* noise-variance
        estimate (:func:`robust_noise_variance`, lagged differences beyond the
        correlation time) for SSE-scale costs.
        """
        self._require_fitted()
        if self.cost_scale == "neg2loglik":
            return 1.0
        return robust_noise_variance(self._y)

    @property
    def parameters(self) -> Dict[str, Any]:
        """Configuration of this cost instance (for result metadata)."""
        return {}

    @property
    def n(self) -> int:
        return self._n

    # ---- to implement -----------------------------------------------------
    @abstractmethod
    def _fit_impl(self, y: np.ndarray, time: Optional[np.ndarray]) -> None: ...

    @abstractmethod
    def _cost_impl(self, start: int, end: int) -> float: ...

    # ---- internals ---------------------------------------------------------
    def _require_fitted(self) -> None:
        if not self._fitted:
            raise ValueError(f"{self.__class__.__name__}.fit(y) must be called first.")

    def _check_bounds(self, start: int, end: int) -> None:
        self._require_fitted()
        if not (0 <= start < end <= self._n):
            raise IndexError(
                f"Segment [{start}, {end}) is outside [0, {self._n}] or empty."
            )

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v!r}" for k, v in self.parameters.items())
        return f"{self.__class__.__name__}({params})"


class _LoglikMixin:
    """Adds an opt-in ``n * log(RSS/n + eps)`` transform to an SSE-scale cost."""

    #: Number of fitted coefficients of the segment model (mean, trend terms...).
    _n_coef: int = 1

    def _init_loglik(self, loglik: bool, variance_floor: float) -> None:
        if variance_floor <= 0:
            raise ValueError("variance_floor must be > 0.")
        self.loglik = bool(loglik)
        self.variance_floor = float(variance_floor)
        if self.loglik:
            self.cost_scale = "neg2loglik"
        # Parameter count for BIC-type penalties, one rule for every cost:
        #   SSE scale     -> the noise variance is ONE global value (it rescales
        #                    the penalty), so a segment owns only its coefficients;
        #   loglik scale  -> each segment has its own variance: coefficients + 1.
        # Matches GaussianCost (mean + variance = 2) and ARCost (c + phi + variance).
        self.n_params = int(self._n_coef) + (1 if self.loglik else 0)

    def _finish(self, rss: float, n: int) -> float:
        if not self.loglik:
            return float(max(rss, 0.0))
        return float(n * math.log(max(rss, 0.0) / n + self.variance_floor))


# --------------------------------------------------------------------------- #
# L2 / piecewise-constant mean
# --------------------------------------------------------------------------- #
class L2Cost(_LoglikMixin, SegmentCost):
    """Sum of squared deviations from the segment mean.

    ``C(a, b) = sum_{i=a}^{b-1} (y_i - mean(y[a:b]))^2``, computed in O(1) from
    prefix sums ``S1 = cumsum(y)`` and ``S2 = cumsum(y^2)``. The series is
    centred before the prefix sums are formed, which does not change the cost
    but avoids catastrophic cancellation on long records with a large mean.

    Parameters
    ----------
    loglik : bool
        If ``True``, return ``n log(SSE/n + variance_floor)`` instead
        (``cost_scale`` becomes ``"neg2loglik"``).
    variance_floor : float
        Additive floor inside the log (only used when ``loglik=True``).
    """

    name = "l2"
    _n_coef = 1  # mean; n_params = 1 (SSE) or 2 (loglik)
    min_size = 1

    def __init__(self, *, loglik: bool = False, variance_floor: float = 1e-12) -> None:
        super().__init__()
        self._init_loglik(loglik, variance_floor)

    @property
    def parameters(self) -> Dict[str, Any]:
        return {"loglik": self.loglik, "variance_floor": self.variance_floor}

    def _fit_impl(self, y: np.ndarray, time: Optional[np.ndarray]) -> None:
        yc = y - y.mean()
        self._s1 = _prefix(yc)
        self._s2 = _prefix(yc * yc)

    def _sse(self, start, end):
        n = end - start
        s1 = self._s1[end] - self._s1[start]
        s2 = self._s2[end] - self._s2[start]
        return np.maximum(s2 - s1 * s1 / n, 0.0)

    def _cost_impl(self, start: int, end: int) -> float:
        return self._finish(float(self._sse(start, end)), end - start)

    def cost_batch(self, starts, end: int) -> np.ndarray:
        self._check_bounds(0, end)
        starts = np.asarray(starts, dtype=int)
        n = end - starts
        out = np.full(starts.shape, math.inf, dtype=float)
        ok = (n >= self.min_size) & (starts >= 0)
        if ok.any():
            sse = self._sse(starts[ok], end)
            if self.loglik:
                out[ok] = n[ok] * np.log(sse / n[ok] + self.variance_floor)
            else:
                out[ok] = sse
        return out


# --------------------------------------------------------------------------- #
# Gaussian mean + variance
# --------------------------------------------------------------------------- #
class GaussianCost(SegmentCost):
    """Gaussian profile likelihood with segment-specific mean *and* variance.

    ``C(a, b) = n log(sigma_hat^2 + variance_floor)`` with
    ``sigma_hat^2 = SSE / n``, which is ``-2 log L`` up to an additive constant.
    Detects changes in level, spread, or both.

    Parameters
    ----------
    variance_floor : float
        Additive floor inside the log; keeps constant segments finite.
    min_size : int
        At least 2 so a variance is defined.
    """

    name = "gaussian"
    cost_scale = "neg2loglik"
    n_params = 2
    min_size = 2

    def __init__(self, *, variance_floor: float = 1e-12, min_size: int = 2) -> None:
        super().__init__()
        if variance_floor <= 0:
            raise ValueError("variance_floor must be > 0.")
        if min_size < 2:
            raise ValueError("GaussianCost needs min_size >= 2 to define a variance.")
        self.variance_floor = float(variance_floor)
        self.min_size = int(min_size)

    @property
    def parameters(self) -> Dict[str, Any]:
        return {"variance_floor": self.variance_floor, "min_size": self.min_size}

    def _fit_impl(self, y: np.ndarray, time: Optional[np.ndarray]) -> None:
        yc = y - y.mean()
        self._s1 = _prefix(yc)
        self._s2 = _prefix(yc * yc)

    def _var(self, start, end):
        n = end - start
        s1 = self._s1[end] - self._s1[start]
        s2 = self._s2[end] - self._s2[start]
        return np.maximum(s2 / n - (s1 / n) ** 2, 0.0)

    def _cost_impl(self, start: int, end: int) -> float:
        n = end - start
        return float(n * math.log(float(self._var(start, end)) + self.variance_floor))

    def cost_batch(self, starts, end: int) -> np.ndarray:
        self._check_bounds(0, end)
        starts = np.asarray(starts, dtype=int)
        n = end - starts
        out = np.full(starts.shape, math.inf, dtype=float)
        ok = (n >= self.min_size) & (starts >= 0)
        if ok.any():
            out[ok] = n[ok] * np.log(self._var(starts[ok], end) + self.variance_floor)
        return out


# --------------------------------------------------------------------------- #
# polynomial trend (linear is degree 1)
# --------------------------------------------------------------------------- #
class PolynomialTrendCost(_LoglikMixin, SegmentCost):
    """Residual sum of squares of a low-order polynomial fit in time.

    Fits ``y = sum_{j=0}^{q} beta_j t^j`` by least squares on each segment and
    returns the RSS. Time is rescaled to ``[-1, 1]`` over the whole record for
    conditioning; the fitted coefficients reported by :meth:`diagnostics` are in
    those rescaled units.

    All segment moments ``sum t^j`` (``j <= 2q``), ``sum t^j y`` (``j <= q``)
    and ``sum y^2`` come from prefix sums, so each segment costs one small
    ``(q+1) x (q+1)`` solve rather than a slice-and-refit.

    Parameters
    ----------
    degree : int
        Polynomial order; 1 (linear) to 3. Higher orders are refused because
        they over-fit short transients.
    loglik, variance_floor :
        As for :class:`L2Cost`.
    """

    name = "poly"
    requires_time = True
    _MAX_DEGREE = 3

    def __init__(
        self,
        degree: int = 2,
        *,
        loglik: bool = False,
        variance_floor: float = 1e-12,
    ) -> None:
        super().__init__()
        if not (1 <= int(degree) <= self._MAX_DEGREE) or int(degree) != degree:
            raise ValueError(
                f"degree must be an integer in [1, {self._MAX_DEGREE}]; got {degree!r}."
            )
        self.degree = int(degree)
        self._n_coef = self.degree + 1  # polynomial coefficients
        self.min_size = self.degree + 2  # one more point than coefficients
        self._init_loglik(loglik, variance_floor)  # sets n_params
        if self.degree == 1:
            self.name = "linear"

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "degree": self.degree,
            "loglik": self.loglik,
            "variance_floor": self.variance_floor,
        }

    def _fit_impl(self, y: np.ndarray, time: Optional[np.ndarray]) -> None:
        assert time is not None  # guaranteed by SegmentCost.fit (requires_time)
        t0, t1 = float(time.min()), float(time.max())
        scale = (t1 - t0) if t1 > t0 else 1.0
        tn = 2.0 * (time - t0) / scale - 1.0
        self._t_scale = (t0, scale)
        yc = y - y.mean()
        q = self.degree
        # prefix sums of t^j for j = 0..2q, and t^j * y for j = 0..q, and y^2
        self._pt = [_prefix(tn**j) for j in range(2 * q + 1)]
        self._pty = [_prefix((tn**j) * yc) for j in range(q + 1)]
        self._pyy = _prefix(yc * yc)

    def _moments(self, start, end):
        St = np.stack([p[end] - p[start] for p in self._pt])  # (2q+1, ...)
        Sty = np.stack([p[end] - p[start] for p in self._pty])  # (q+1, ...)
        Syy = self._pyy[end] - self._pyy[start]
        return St, Sty, Syy

    def _solve_rss(self, St, Sty, Syy):
        """RSS for one segment from its moments (scalars)."""
        q = self.degree
        G = np.empty((q + 1, q + 1))
        for i in range(q + 1):
            for j in range(q + 1):
                G[i, j] = St[i + j]
        beta, *_ = np.linalg.lstsq(G, Sty, rcond=None)
        return float(max(Syy - float(beta @ Sty), 0.0)), beta

    def _cost_impl(self, start: int, end: int) -> float:
        St, Sty, Syy = self._moments(start, end)
        rss, _ = self._solve_rss(St, Sty, Syy)
        return self._finish(rss, end - start)

    def cost_batch(self, starts, end: int) -> np.ndarray:
        self._check_bounds(0, end)
        starts = np.asarray(starts, dtype=int)
        n = end - starts
        out = np.full(starts.shape, math.inf, dtype=float)
        ok = (n >= self.min_size) & (starts >= 0)
        if not ok.any():
            return out
        St, Sty, Syy = self._moments(starts[ok], end)  # shapes (2q+1,m),(q+1,m),(m,)
        q = self.degree
        m = St.shape[1]
        G = np.empty((m, q + 1, q + 1))
        for i in range(q + 1):
            for j in range(q + 1):
                G[:, i, j] = St[i + j]
        rhs = Sty.T[:, :, None]  # (m, q+1, 1)
        # batched least squares via pseudo-inverse (small, well-conditioned after rescale)
        beta = np.linalg.pinv(G) @ rhs  # (m, q+1, 1)
        rss = np.maximum(Syy - np.einsum("mi,mi->m", beta[:, :, 0], Sty.T), 0.0)
        if self.loglik:
            out[ok] = n[ok] * np.log(rss / n[ok] + self.variance_floor)
        else:
            out[ok] = rss
        return out

    def diagnostics(self, start: int, end: int) -> Dict[str, Any]:
        """Fitted coefficients (in rescaled time) and RSS for one segment."""
        self._check_bounds(start, end)
        St, Sty, Syy = self._moments(start, end)
        rss, beta = self._solve_rss(St, Sty, Syy)
        out: Dict[str, Any] = {"rss": rss, "coefficients": beta.tolist()}
        if self.degree >= 1:
            out["intercept"] = float(beta[0])
            out["slope"] = float(beta[1])
        return out


class LinearTrendCost(PolynomialTrendCost):
    """Residual sum of squares of a straight-line fit ``y = alpha + beta t``.

    A named alias for :class:`PolynomialTrendCost` with ``degree=1``; see that
    class for details. :meth:`diagnostics` returns ``intercept``, ``slope``
    and ``rss``.
    """

    name = "linear"

    def __init__(self, *, loglik: bool = False, variance_floor: float = 1e-12) -> None:
        super().__init__(degree=1, loglik=loglik, variance_floor=variance_floor)


# --------------------------------------------------------------------------- #
# Huber robust location
# --------------------------------------------------------------------------- #
def huber_rho(r: np.ndarray, delta: float) -> np.ndarray:
    """Huber loss ``rho_delta(r)``: quadratic inside ``|r| <= delta``, linear outside."""
    a = np.abs(r)
    return np.where(a <= delta, 0.5 * r * r, delta * (a - 0.5 * delta))


def huber_location(
    x: np.ndarray, scale: float, delta: float, *, max_iter: int, tol: float
) -> float:
    """Huber M-estimate of location by iteratively re-weighted least squares."""
    m = float(np.median(x))
    if scale <= 0 or x.size < 2:
        return m
    for _ in range(max_iter):
        r = (x - m) / scale
        w = np.where(np.abs(r) <= delta, 1.0, delta / np.maximum(np.abs(r), 1e-300))
        m_new = float(np.sum(w * x) / np.sum(w))
        if abs(m_new - m) <= tol * max(1.0, abs(m)):
            m = m_new
            break
        m = m_new
    return m


class HuberCost(_LoglikMixin, SegmentCost):
    """Robust segment cost using the Huber loss around an M-estimated location.

    ``C(a, b) = 2 s^2 * sum_i rho_delta((y_i - m_ab) / s)`` where ``m_ab`` is
    the Huber location of the segment and ``s`` is a *global* robust scale
    (``1.4826 * MAD``). Because ``rho_delta(r) = r^2 / 2`` for small ``r``, the
    cost equals the ordinary SSE when there are no outliers, and grows only
    linearly in the size of gross residuals otherwise.

    Parameters
    ----------
    delta : float
        Huber threshold in units of the robust scale. ``1.345`` gives 95%
        Gaussian efficiency and is the conventional default.
    max_iter, tol :
        IRLS controls for the location estimate.
    loglik, variance_floor :
        As for :class:`L2Cost`.

    Notes
    -----
    There is no prefix-sum shortcut for an M-estimate, so each segment is fitted
    in O(n); results are memoised. Use ``step`` / ``candidate_indices`` in the
    DP for long records.
    """

    name = "huber"
    _n_coef = 1  # location; n_params = 1 (SSE) or 2 (loglik)
    min_size = 2

    def __init__(
        self,
        delta: float = 1.345,
        *,
        max_iter: int = 30,
        tol: float = 1e-8,
        loglik: bool = False,
        variance_floor: float = 1e-12,
    ) -> None:
        super().__init__()
        if delta <= 0:
            raise ValueError("delta must be > 0.")
        self.delta = float(delta)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self._init_loglik(loglik, variance_floor)
        self._cache: Dict[tuple, float] = {}

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "delta": self.delta,
            "loglik": self.loglik,
            "variance_floor": self.variance_floor,
        }

    def _fit_impl(self, y: np.ndarray, time: Optional[np.ndarray]) -> None:
        med = float(np.median(y))
        mad = float(np.median(np.abs(y - med)))
        s = 1.4826 * mad
        if s <= 0.0:
            s = float(np.std(y))
        self._scale = float(max(s, np.finfo(float).eps))
        self._cache.clear()

    def _cost_impl(self, start: int, end: int) -> float:
        key = (start, end)
        if key in self._cache:
            return self._cache[key]
        x = self._y[start:end]
        m = huber_location(
            x, self._scale, self.delta, max_iter=self.max_iter, tol=self.tol
        )
        r = (x - m) / self._scale
        val = self._finish(
            2.0 * self._scale**2 * float(np.sum(huber_rho(r, self.delta))), end - start
        )
        self._cache[key] = val
        return val

    def location(self, start: int, end: int) -> float:
        """Huber location estimate of a segment (diagnostic)."""
        self._check_bounds(start, end)
        return huber_location(
            self._y[start:end],
            self._scale,
            self.delta,
            max_iter=self.max_iter,
            tol=self.tol,
        )


# --------------------------------------------------------------------------- #
# AR(p)
# --------------------------------------------------------------------------- #
class ARCost(SegmentCost):
    """Conditional-least-squares AR(p) segment cost.

    Fits ``y_t = c + sum_{j=1}^{p} phi_j y_{t-j} + e_t`` on the segment's
    interior rows ``t = a+p, ..., b-1`` and returns
    ``C(a, b) = n_eff * log(sigma_e^2 + variance_floor)`` with
    ``n_eff = (b - a) - p`` rows and ``sigma_e^2`` the innovation variance.
    This is ``-2 log L`` of the conditional Gaussian likelihood up to a
    constant, so a change in dynamics (``phi``) or in innovation level is
    detected even when the marginal mean and variance barely move.

    Because serial dependence is modelled explicitly, this cost should
    normally be used on the *raw* series, not on block means — the two are
    alternative treatments of autocorrelation, not complementary ones.

    Parameters
    ----------
    order : int
        ``p``; 1 to 3 are the intended range (higher orders are allowed but
        need long segments).
    variance_floor : float
        Additive floor inside the log.

    Notes
    -----
    ``min_size`` is ``2 * order + 4`` so that every admissible segment has at
    least ``order + 3`` more equations than unknowns. Each segment is a small
    least-squares solve; results are memoised.
    """

    name = "ar"
    cost_scale = "neg2loglik"
    handles_autocorrelation = True

    def __init__(self, order: int = 1, *, variance_floor: float = 1e-12) -> None:
        super().__init__()
        if int(order) != order or order < 1:
            raise ValueError(f"order must be a positive integer; got {order!r}.")
        if variance_floor <= 0:
            raise ValueError("variance_floor must be > 0.")
        self.order = int(order)
        self.variance_floor = float(variance_floor)
        self.n_params = self.order + 2  # c, phi_1..p, sigma^2
        self.min_size = 2 * self.order + 4
        self._cache: Dict[tuple, tuple] = {}

    @property
    def parameters(self) -> Dict[str, Any]:
        return {"order": self.order, "variance_floor": self.variance_floor}

    def _fit_impl(self, y: np.ndarray, time: Optional[np.ndarray]) -> None:
        if y.size < self.min_size:
            warnings.warn(
                f"ARCost(order={self.order}) needs at least {self.min_size} samples "
                f"per segment but the whole series has only {y.size}; every segment "
                "will cost inf.",
                stacklevel=2,
            )
        self._cache.clear()

    def _fit_segment(self, start: int, end: int) -> tuple:
        key = (start, end)
        if key in self._cache:
            return self._cache[key]
        p = self.order
        y = self._y[start:end]
        target = y[p:]
        cols = [np.ones(target.size)] + [y[p - j : y.size - j] for j in range(1, p + 1)]
        X = np.column_stack(cols)
        beta, *_ = np.linalg.lstsq(X, target, rcond=None)
        resid = target - X @ beta
        sigma2 = float(np.mean(resid * resid))
        res = (beta, sigma2, int(target.size))
        self._cache[key] = res
        return res

    def _cost_impl(self, start: int, end: int) -> float:
        _, sigma2, n_eff = self._fit_segment(start, end)
        return float(n_eff * math.log(sigma2 + self.variance_floor))

    def diagnostics(self, start: int, end: int) -> Dict[str, Any]:
        """Fitted intercept, AR coefficients and innovation variance."""
        self._check_bounds(start, end)
        if end - start < self.min_size:
            raise ValueError(
                f"Segment length {end - start} < min_size {self.min_size} for AR({self.order})."
            )
        beta, sigma2, n_eff = self._fit_segment(start, end)
        return {
            "intercept": float(beta[0]),
            "phi": beta[1:].tolist(),
            "sigma2": sigma2,
            "n_eff": n_eff,
        }


# --------------------------------------------------------------------------- #
# trend + AR(p): one model that covers level, trend, variance and memory
# --------------------------------------------------------------------------- #
class TrendARCost(SegmentCost):
    r"""Polynomial trend with AR(``p``) errors, fitted by conditional least squares.

    Each segment follows

    .. math::

        y_t = \beta_0 + \beta_1 u_t + \dots + \beta_q u_t^q
              + \sum_{j=1}^{p} \phi_j y_{t-j} + e_t,

    with ``u`` the record's time axis rescaled to ``[-1, 1]``. Rows
    ``t = a+p, ..., b-1`` are used (the first ``p`` samples of a segment are
    conditioned on), and the cost is

    ``C(a, b) = n_rows * log(RSS / n_rows + variance_floor)``,

    the conditional Gaussian ``-2 log L`` up to an additive constant.

    Why this cost exists
    --------------------
    It contains the simpler costs as special cases, which removes their
    individual blind spots: the trend terms stop an AR model from explaining a
    ramp as "long memory", the ``phi`` terms stop a trend/level model from
    reading autocorrelated wander as regime changes, and each segment gets its
    own innovation variance. Because serial dependence is modelled per segment,
    use it with plain ``penalty="bic"`` — ``"bic_tau"`` is refused, and is not
    needed. ``degree=0`` reproduces :class:`ARCost` exactly.

    In a comparison on synthetic records with known answers (level jump,
    variance change, ``phi`` change, ramp-then-flat, stationary) it was the only
    cost that recovered the right number of segments in all five, where
    ``linear``/``gaussian``/``ar`` each failed at least one. Two caveats
    remain: consecutive ramps tend to merge into one segment, and a smooth
    exponential approach has no sharp end for any cost.

    Parameters
    ----------
    degree : int
        Trend order ``q``: ``0`` (level only, i.e. AR) to 3.
    order : int
        AR order ``p`` (>= 1).
    variance_floor : float
        Additive floor inside the log.

    Notes
    -----
    All the moments needed for the ``(q + 1 + p)``-dimensional normal equations
    come from prefix sums, so a segment costs one small solve rather than a
    refit: ``O(1)`` in the segment length, like the other costs here, but with
    a larger constant. ``min_size`` is ``2 * (q + 1 + p) + 2`` so every
    admissible segment has comfortably more rows than unknowns.
    """

    name = "trend_ar"
    cost_scale = "neg2loglik"
    requires_time = True
    handles_autocorrelation = True
    _MAX_DEGREE = 3

    def __init__(
        self, degree: int = 1, order: int = 1, *, variance_floor: float = 1e-12
    ) -> None:
        super().__init__()
        if int(degree) != degree or not (0 <= int(degree) <= self._MAX_DEGREE):
            raise ValueError(
                f"degree must be an integer in [0, {self._MAX_DEGREE}]; got {degree!r}."
            )
        if int(order) != order or order < 1:
            raise ValueError(f"order must be a positive integer; got {order!r}.")
        if variance_floor <= 0:
            raise ValueError("variance_floor must be > 0.")
        self.degree = int(degree)
        self.order = int(order)
        self.variance_floor = float(variance_floor)
        self._n_cols = self.degree + 1 + self.order  # trend terms + lags
        self.n_params = self._n_cols + 1  # + innovation variance
        self.min_size = 2 * self._n_cols + 2

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "degree": self.degree,
            "order": self.order,
            "variance_floor": self.variance_floor,
        }

    def _fit_impl(self, y: np.ndarray, time: Optional[np.ndarray]) -> None:
        n = y.size
        t = np.arange(n, dtype=float) if time is None else np.asarray(time, dtype=float)
        span = float(t[-1] - t[0]) if n > 1 and t[-1] > t[0] else 1.0
        u = 2.0 * (t - t[0]) / span - 1.0
        cols = [u**j for j in range(self.degree + 1)]
        for lag in range(1, self.order + 1):
            lagged = np.zeros(n)
            lagged[lag:] = y[:-lag]
            cols.append(lagged)
        X = np.stack(cols, axis=1)
        yy = y.astype(float, copy=True)
        # The first `order` rows have no complete lag vector; zero them so they
        # contribute nothing to any prefix sum (they are never inside a segment's
        # row range either).
        X[: self.order] = 0.0
        yy[: self.order] = 0.0
        self._cxx = np.concatenate(
            [
                np.zeros((1, self._n_cols, self._n_cols)),
                np.cumsum(X[:, :, None] * X[:, None, :], axis=0),
            ]
        )
        self._cxy = np.concatenate(
            [np.zeros((1, self._n_cols)), np.cumsum(X * yy[:, None], axis=0)]
        )
        self._cyy = np.concatenate([[0.0], np.cumsum(yy * yy)])

    def _moments(self, starts: np.ndarray, end: int):
        """Segment moments for rows ``t = start + order .. end - 1``."""
        a = np.asarray(starts, dtype=int) + self.order
        return (
            self._cxx[end] - self._cxx[a],
            self._cxy[end] - self._cxy[a],
            self._cyy[end] - self._cyy[a],
        )

    def _solve(self, starts: np.ndarray, end: int):
        G, b, syy = self._moments(starts, end)
        beta = (np.linalg.pinv(G) @ b[:, :, None])[:, :, 0]
        rss = np.maximum(syy - np.einsum("mi,mi->m", beta, b), 0.0)
        n_rows = (end - np.asarray(starts, dtype=int) - self.order).astype(float)
        return beta, rss, n_rows

    def cost_batch(self, starts, end: int) -> np.ndarray:
        self._check_bounds(0, end)
        starts = np.asarray(starts, dtype=int)
        out = np.full(starts.shape, math.inf, dtype=float)
        ok = ((end - starts) >= self.min_size) & (starts >= 0)
        if ok.any():
            _, rss, n_rows = self._solve(starts[ok], end)
            out[ok] = n_rows * np.log(rss / n_rows + self.variance_floor)
        return out

    def _cost_impl(self, start: int, end: int) -> float:
        _, rss, n_rows = self._solve(np.array([start]), end)
        return float(n_rows[0] * math.log(rss[0] / n_rows[0] + self.variance_floor))

    def diagnostics(self, start: int, end: int) -> Dict[str, Any]:
        """Fitted trend coefficients (in rescaled time), ``phi``, and variance.

        The trend coefficients are **short-run** effects of the dynamic
        regression: the implied trend of the series itself is
        ``beta_j / (1 - sum(phi))``. ``"trend_slope"`` reports that long-run
        value for the linear term (``degree >= 1``), in rescaled time.
        """
        self._check_bounds(start, end)
        beta, rss, n_rows = self._solve(np.array([start]), end)
        coefs = beta[0]
        phi = coefs[self.degree + 1 :]
        out: Dict[str, Any] = {
            "trend_coefficients": coefs[: self.degree + 1].tolist(),
            "phi": phi.tolist(),
            "sigma2": float(rss[0] / n_rows[0]),
            "n_rows": int(n_rows[0]),
            "rss": float(rss[0]),
        }
        if self.degree >= 1:
            denom = 1.0 - float(np.sum(phi))
            out["trend_slope"] = (
                float(coefs[1] / denom) if abs(denom) > 1e-12 else math.nan
            )
        return out


# --------------------------------------------------------------------------- #
# kernel (interface only)
# --------------------------------------------------------------------------- #
class KernelCost(SegmentCost):
    """Placeholder for a nonparametric (RBF-kernel) segment cost.

    The kernel cost ``C(a, b) = sum_i k(y_i, y_i) - (1/n) sum_{i,j} k(y_i, y_j)``
    detects distributional change without a parametric model, but needs an
    ``O(n^2)`` Gram matrix (or a random-feature approximation) that is out of
    scope for this release. The class exists so the registry and the
    :class:`SegmentCost` interface already accommodate it; instantiating it
    raises ``NotImplementedError`` with this explanation.
    """

    name = "kernel"
    cost_scale = "sse"
    n_params = 1
    min_size = 2

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(
            "KernelCost is not implemented in this release. It is reserved for a "
            "nonparametric RBF-kernel segment cost; use 'gaussian', 'ar' or 'huber' "
            "for distributional changes in the meantime."
        )

    def _fit_impl(self, y, time):  # pragma: no cover - unreachable
        raise NotImplementedError

    def _cost_impl(self, start, end):  # pragma: no cover - unreachable
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #
COST_REGISTRY: Dict[str, type] = {
    "l2": L2Cost,
    "gaussian": GaussianCost,
    "linear": LinearTrendCost,
    "poly": PolynomialTrendCost,
    "polynomial": PolynomialTrendCost,
    "huber": HuberCost,
    "ar": ARCost,
    "trend_ar": TrendARCost,
    "kernel": KernelCost,
}


def build_segment_cost(cost, **kwargs: Any) -> SegmentCost:
    """Resolve a cost name (or pass through an instance) to a :class:`SegmentCost`.

    Parameters
    ----------
    cost : str or SegmentCost
        Registry key (``"l2"``, ``"gaussian"``, ``"linear"``, ``"poly"``,
        ``"huber"``, ``"ar"``, ``"kernel"``) or an already-built instance.
    **kwargs :
        Forwarded to the cost constructor (e.g. ``order=2`` for ``"ar"``,
        ``degree=2`` for ``"poly"``, ``loglik=True`` for SSE-scale costs).
    """
    if isinstance(cost, SegmentCost):
        if kwargs:
            raise ValueError(
                "Cannot pass constructor kwargs together with a cost instance."
            )
        return cost
    if not isinstance(cost, str):
        raise TypeError(
            f"cost must be a name or SegmentCost instance; got {type(cost).__name__}."
        )
    key = cost.lower()
    if key not in COST_REGISTRY:
        raise ValueError(
            f"Unknown segment cost {cost!r}. Valid choices: {sorted(COST_REGISTRY)}"
        )
    return COST_REGISTRY[key](**kwargs)
