# Dynamic-programming steady-state detection

`quends.steady_state` is an **opt-in** extension that locates the start of the
steady state with global, model-based methods instead of the sliding-window
heuristics in `quends.base.trim`. Nothing in the existing pipeline changes
unless you call it.

```python
import quends as qnds
from quends.steady_state import detect_steady_state

ds = qnds.from_csv("run.csv", "Q")
res = ds.detect_steady_state("Q", method="suffix", n_blocks=20)   # no trimming
print(res.status, res.candidate_index, res.candidate_time)

trimmed = ds.trim("Q", method="suffix", n_blocks=20,
                  checks={"slope": 0.5, "min_ess": 50})            # trims only if accepted
```

`trim` and `detect_steady_state` take the **same** `method=` names and the
**same** detector options, so moving from a query to a trim means changing one
word:

```python
ds.detect_steady_state("Q", method="dp", cost="gaussian", penalty="bic_tau", step=4)
ds.trim(              "Q", method="dp", cost="gaussian", penalty="bic_tau", step=4)
```

## No hidden lower bound

Every detector treats the **first observation as an admissible steady-state
start**. There is no built-in `t >= 100`, `start_time = 100` or similar floor.
The only implicit exclusions are *structural* (a segment must be long enough
for its cost to exist; a suffix must hold at least two blocks) and they are
reported in the result's `metadata`. To impose a bound, pass it explicitly:
`min_index=` (samples) to any detector, or `start_time=` to the trim strategy.

## Method families

| Family | Function | Question answered | Output |
|---|---|---|---|
| A — global segmentation | `segment_dynamic_programming(y, cost, ...)` | Where does the process change regime? | `SegmentationResult` (all breakpoints) |
| B — suffix locator | `detect_steady_state_suffix(y, ...)` | After what point is the rest one stable regime? | `SteadyStateResult` |
| C — terminal DP | `detect_terminal_segment_dp(y, ...)` | Transient prefix (piecewise) + one designated stationary tail | `SteadyStateResult` with the prefix segmentation attached |
| MSER baseline | `mser(y, batch_size=...)` | Classical marginal-standard-error truncation | `SteadyStateResult` |

`detect_steady_state(y, method=...)` dispatches to any of them
(`"suffix"`, `"dp"`, `"terminal_dp"`, `"mser"`) and optionally gates the
candidate (see *Validation*).

### A. Exact dynamic programming

Segments are half-open `[start, end)`; a breakpoint is the index where a new
segment begins. The recurrence

$$D(k, t) = \min_{s < t}\big[D(k-1, s) + C(s, t)\big]$$

is solved exactly with a predecessor table and traceback, vectorised over
`s` through each cost's `cost_batch`. Either fix `n_segments`, or search
`K = 1..max_segments` with a penalty:

| `penalty` | Value | Notes |
|---|---|---|
| `"none"` | 0 | only with `n_segments` |
| `"bic"` | $K\,d\,\log n$ | $d$ = parameters per segment |
| `"bic_effective"` | $K\,d\,\log n_\text{eff}$ | $n_\text{eff} = n/\tau_\text{int}$ |
| `"bic_tau"` | $\tau_\text{int}\,K\,d\,\log n_\text{eff}$ | **recommended for autocorrelated data**; τ_int from the tail, refined |
| `"mdl"` | $K\,d\,\log n + (K-1)\log n$ | extra term for breakpoint positions |

Penalties are defined on the $-2\log L$ scale. For SSE-scale costs they are
multiplied by a robust estimate of the **marginal** noise variance: the MAD of
lag-$L$ differences with $L = \lceil 2\tau_\text{int}\rceil$ (τ_int from the tail).
Lag-1 differences, the classical choice, underestimate the variance of
autocorrelated noise (≈0.4× for AR(1) φ = 0.6, ≈0.1× for φ = 0.9). The value and
lag are recorded in `metadata["noise_variance_for_penalty"]` and
`metadata["noise_variance_lag"]`.

**Parameters per segment (`d`)** follow one rule: an SSE-scale cost treats the
noise variance as a single global value, so a segment owns only its
coefficients; a likelihood-scale cost (`gaussian`, `ar`, or `loglik=True`) gives
each segment its own variance, adding 1.

**Autocorrelated noise: use `penalty="bic_tau"`.** All other BIC-type
penalties assume independent samples. With correlated noise each spurious cut
fits random slow excursions about τ_int times better than it would for
independent noise, so plain `bic` split stationary AR(0.6)/AR(0.9) records into
5–6 segments. The alternative is the `trend_ar` cost, which models the correlation per
segment and needs no penalty correction at all. `bic_tau` puts the comparison on the effective scale. The fit cost is
$-2\log L$ computed as if the samples were independent, so it overstates the
evidence by about τ_int; the BIC sample count must then also be
$n_\text{eff} = n/\tau_\text{int}$, giving $\tau_\text{int}K d \log n_\text{eff}$.
**Both factors are needed**: scaling by τ_int while leaving $\log n$ in place
over-penalises at low effective sample size — on a CGYRO trace with
τ_int = 100 and n = 1014 (ESS ≈ 10) it was 3x too strong and collapsed the fit
to K = 1, i.e. a non-detection reported as `start = 0`. In tests it gave K = 1 on all 30 stationary records
(`l2`, `linear`, `gaussian`) while still finding a genuine level jump within
6 samples. It is refused together with `block_width` (double correction) and
with the `ar` cost (which models the correlation itself); in `terminal_dp` it
scales only the part whose cost does not model correlation
(`metadata["penalty_tau_factors"]`). `bic_effective` does **not** help: it
lowers the penalty.

### Segment costs

| Key | Class | Scale | Params/segment `d` (SSE / `loglik=True`) | Notes |
|---|---|---|---|---|
| `l2` | `L2Cost` | SSE (or `loglik=True`) | 1 / 2 | mean shift |
| `gaussian` | `GaussianCost` | $-2\log L$ | 2 | mean and variance shift |
| `linear` | `LinearTrendCost` | SSE (or `loglik=True`) | 2 / 3 | piecewise linear |
| `poly` | `PolynomialTrendCost(degree)` | SSE (or `loglik=True`) | degree + 1 / degree + 2 | degree 1–3 |
| `huber` | `HuberCost(delta)` | SSE-like (or `loglik=True`) | 1 / 2 | IRLS Huber location, MAD scale |
| `ar` | `ARCost(order)` | $-2\log L$ | order + 2 | conditional-LS AR(p) |
| `trend_ar` | `TrendARCost(degree, order)` | $-2\log L$ | degree + order + 2 | **trend with AR(p) errors — recommended**; see below |
| `kernel` | `KernelCost` | — | — | interface stub, raises `NotImplementedError` |

Costs are prefix-sum based where possible ($O(1)$ per segment) and expose
`diagnostics(start, end)` for fitted parameters.

#### `trend_ar`: one model instead of choosing one

Each segment follows a polynomial trend with AR($p$) errors,

$$y_t = \beta_0 + \beta_1 u_t + \dots + \beta_q u_t^q + \sum_{j=1}^{p}\phi_j y_{t-j} + e_t,$$

fitted by conditional least squares (prefix sums, so still $O(1)$ per segment,
with a larger constant). It contains the simpler costs as special cases —
`degree=0` reproduces `ar` exactly — which removes their individual blind
spots, and **it needs no τ_int penalty correction**: use plain `penalty="bic"`
(`bic_tau` is refused, and blocking warns).

On synthetic records with known answers (5 noise seeds each, `bic`,
`min_segment_size=20`), counting how often the number of segments was right:

| Record (truth) | `linear`+`bic_tau` | `gaussian`+`bic_tau` | `ar`+`bic` | **`trend_ar`+`bic`** |
|---|---|---|---|---|
| stationary AR(.6) / AR(.9), K=1 | 5/5 | 5/5 | 5/5 | **5/5** |
| level jump, K=2 | 5/5 | 5/5 | 5/5 | **5/5** |
| noise level ×2, K=2 | 1/5 | 5/5 | 5/5 | **5/5** |
| φ 0.9→0.3 at fixed variance, K=2 | 0/5 | 0/5 | 5/5 | **5/5** |
| ramp then flat, K=2 | 4/5 | 0/5 | 0/5 | **5/5** |

The φ-change row also shows why a per-segment correlation model beats a global
τ_int correction: there τ_int differs between the two regimes (≈19 and ≈2), so
the single tail estimate used by `bic_tau` under-penalises the first half and
splits the record into 6 pieces.

`diagnostics(a, b)` returns the fitted coefficients, `phi`, `sigma2` and
`trend_slope`. Note the coefficients are *short-run* effects of the dynamic
regression; the implied trend of the series is $\beta_j / (1 - \sum_j \phi_j)$,
which is what `trend_slope` reports.

**Limitations:** consecutive ramps tend to merge into one segment (a two-ramp
record gave K = 2 instead of 3, though the steady start was still within ~10 of
the truth), and a smooth exponential approach has no sharp end for any cost —
on the decay test it returned starts of 128–212 where the decay falls below the
noise at ≈111. It is also the slowest cost (≈1.4 s versus 0.9 s for `linear`
and 0.07 s for `gaussian` on n = 1200 with `step=2`), so use `step` on long
records.

### B. Suffix locator

For each candidate `t` the suffix `y[t:]` is scored by stability diagnostics
(smaller = more stable):

| Name | Definition |
|---|---|
| `mean` | $\mathrm{SD}(\text{block means}) / (\mathrm{SD}(S_t)+\epsilon)$ |
| `slope` | $\lvert\beta_1\rvert / (\mathrm{SD}(S_t)+\epsilon)$, time rescaled to $[0,1]$ |
| `variance` | $\mathrm{SD}\big(\log(s_b^2+\epsilon)\big)$ across blocks |
| `acf` | mean over lags of $\mathrm{Var}_b[\rho_b(\ell)]$ (ACF *shape* variability, not autocorrelation itself) |
| `cusum` | $\max_k \lvert S_k\rvert / (s\sqrt n+\epsilon)$ |
| `huber` | mean Huber loss of MAD-standardised residuals |

Presets: `core3`, `core4_acf` (default), `robust4` (= `core3_huber`, one
implementation), `core4_huber`, `drift`, `extended`, `variance_acf`,
`mean_acf`, `mean_variance_acf`, `slope_variance_acf`, or any
`{diagnostic: weight}` dict. `normalize="robust_05_95"` rescales each
diagnostic across candidates before weighting (off by default).

**Blocking matters.** Two schemes are available:

* `block_width=int|"auto"` — the same width for every suffix. Under
  stationarity each block diagnostic is flat in expectation but its
  *sampling noise grows as the suffix shrinks*, so `selection="global_min"`
  is biased towards the end of the record (a winner's-curse effect; on a
  stationary AR(1) of length 1200 the argmin typically lands beyond 1100).
* `n_blocks=int` — the same number of blocks for every suffix (width
  `(n-t)//n_blocks`). All candidates then share one sampling distribution and
  the plateau is gently increasing in `t`, giving a genuine interior minimum
  at the transient end. **Recommended with `global_min`.**

Selection rules (`selection=`): `"global_min"` (default),
`"earliest_near_optimal"` (needs `tolerance`, absolute in objective units) and
`"earliest_persistent"` (needs `tolerance` and `persistence`). No default
tolerance exists — these must be chosen for the data.

### C. Terminal (asymmetric) DP

`detect_terminal_segment_dp` segments the prefix with a transient cost
(default piecewise `linear`) and scores the tail with a terminal cost
(default `ar`):

* `mode="unified_likelihood"` (default) — both costs on the $-2\log L$ scale
  so they add, with one BIC-type penalty for the whole model. SSE-scale
  transient costs are rebuilt with `loglik=True`; this is recorded in
  `metadata["scale_conversion"]`.
* `mode="normalized_mixture"` (**experimental**) — each term normalised across
  candidates and mixed with a required `lambda_`. No value is claimed to be
  preferable.

`t = 0` (no transient at all) is a candidate whenever `min_index == 0`.

### MSER

$\mathrm{MSER}(d) = \mathrm{SSE}(y[d:]) / (n-d)^2$, minimised over
$d \le$ `max_fraction`·n (default one half, the estimator's standard
definition, configurable). `batch_size` applies the rule to batch means;
`"auto"` uses `round(tau_int)`.

## Autocorrelation

`estimate_autocorrelation(y, start=0)` reuses the package's Geyer
initial-positive estimator (`quends.base.utils`) and returns an
`AutocorrelationInfo` with a `valid` flag and the `window_start` it used.

### Never estimate τ_int on the whole record

A transient inflates τ_int badly: the slow approach keeps neighbouring samples
on the same side of the mean for hundreds of lags, which the estimator reads as
long memory. On an exponential decay (time constant 80) over AR(1) noise with a
true τ_int of 3–4.5, the whole-record estimate was **39–51**; with a time
constant of 250 it was **210** against a true ≈5.

Every τ_int-dependent setting therefore starts from the **tail** of the record
(`estimate_autocorrelation_tail`, last half by default):

| Setting | Uses τ_int for |
|---|---|
| `block_width="auto"` (suffix, dp) / `batch_size="auto"` (mser) | width = `round(τ_int)` |
| `n_blocks=` (suffix) | shortest scorable tail = `n_blocks × max(2, ceil(τ_int), acf_lags+2 if acf)` |
| `min_segment_size="auto"` (dp, opt-in) | `ceil(10 · τ_int)` samples |
| `penalty="bic_effective"` (dp, terminal_dp) | `n_eff = n / τ_int` |
| `penalty="bic_tau"` (dp, terminal_dp) | penalty × τ_int |

### Refinement on the detected steady segment

`detect_steady_state` (and everything built on it: `DataStream`/`Ensemble`
methods, `trim(method="dp")`, the CLI) then refines the estimate:

1. τ_int from the last `tau_tail_fraction` of the record (default 0.5).
2. Detect `t*`.
3. Re-estimate τ_int on `y[min(t*, tail_start):]` — the window only ever
   *extends* the tail; a `t*` inside the tail keeps the tail estimate and sets
   `start_inside_tail_window=True`.
4. Repeat until `round(τ_int)` stops changing, at most `tau_max_iter` runs
   (default 5; `1` = tail estimate only).

It runs only when τ_int actually affects the call, and not when you pass
`tau_info=` yourself. The record is in `result.metadata["tau_refinement"]`
(iterations, convergence, notes) and the estimate used is `result.autocorrelation`.
On the test signals it converged in 1–2 runs with τ_int back in the correct range.

Calling a detector function directly (e.g. `detect_steady_state_suffix`) uses
the tail estimate without refinement.

**Assumption:** the tail is closer to steady than the whole record. If the
transient lasts longer than `tau_tail_fraction` of the record, the initial
estimate is also inflated; `start_inside_tail_window` and validation on the
final segment are the checks for that.

Combining `block_width` with `bic_effective` is refused (double correction);
`ar` costs on block means warn. Note that `bic_effective` *lowers* the penalty
(`log n_eff < log n`), so it cannot prevent over-segmentation of
autocorrelated noise; blocking or `mdl` did in the tests.

## Validation (gating)

`validate_steady_state(y, start_index, checks={...})` computes every
diagnostic on the suffix and gates only those you threshold:

| Check | Passes if | Check | Passes if |
|---|---|---|---|
| `slope`, `cusum`, `mean`, `variance`, `acf`, `huber` | value ≤ threshold | `min_samples`, `min_ess` | value ≥ threshold |
| `adf_pvalue` (optional) | ≤ threshold | `kpss_pvalue` (optional) | ≥ threshold |

There are **no built-in thresholds**. Without `checks`, `accepted` is `None`
and the result status is `"candidate_only"`; with checks it becomes
`"accepted"` or `"rejected"`. `locate_and_validate(..., search_next=True)`
tries the other local minima of the suffix objective when the first candidate
is rejected, recording every trial.

## Result types and statuses

`SteadyStateResult` carries `status`, `method`, `candidate_index/time`,
`start_index/time` (`None` when rejected), `accepted`, `objective_value`, `n`,
`diagnostics`, and optional `validation`, `segmentation`, `autocorrelation`,
`metadata` (objective curves, candidate grids, runtimes). Statuses:
`accepted`, `candidate_only`, `rejected`, `insufficient_data`,
`no_admissible_segmentation`.

Serialization lives at the result layer: `result_to_dict`, `result_to_json`
(`include_curves=True` to keep the curves), `results_to_dataframe` for a
member table, `SteadyStateResult.to_record()` for one flat row.

## DataStream, Ensemble, trim, CLI

* `DataStream.detect_steady_state(column, method=..., checks=..., **kwargs)` —
  pure query, no history entry.
* `Ensemble.detect_steady_state(column, **kwargs)` → `{"member_0000": ..., ...}`.
* `DataStream.trim(column, method="suffix" | "dp" | "terminal_dp" | "mser",
  **detector_options, checks=)` — the detector name goes in `method=`, exactly
  as in `detect_steady_state`, and its options are written flat
  (`cost="gaussian"`, `penalty="bic_tau"`, `n_blocks=20`, `step=4` …). The
  aliases `"dynamic_programming"` / `"segmentation"` (→ `dp`) and `"terminal"`
  (→ `terminal_dp`) are accepted too, and the classical method names
  (`"std"`, `"threshold"`, `"rolling_variance"`, `"self_consistent"`, `"iqr"`,
  `"mean_variation"`) keep working unchanged, so one `trim` call covers every
  strategy. `DynamicProgrammingTrimStrategy` sits behind the standard
  `TrimDataStreamOperation`; `trim_metadata` gains `status`,
  `candidate_index`, `steady_state_result`. Unlike the classical strategies it
  runs **no ADF pre-check** (`require_stationary=True` restores it) and does
  **not drop leading non-positive samples** (`drop_leading_nonpositive=True`
  restores it), because its inputs are expected to start non-stationary.
  The older spelling `trim(method="dp", detector="suffix",
  detector_kwargs={...})` still works: `detector=` overrides the detector
  implied by `method=`, and a flat keyword overrides the same key inside
  `detector_kwargs`.
* `Ensemble.trim(column, method=..., **detector_options)` — the same names and
  options, applied member by member (members whose trim comes back empty are
  dropped, as for the classical strategies).
* `python -m quends steady-state <file> <variable> [--method ...] [--check name=value ...] [--json out.json]`.

## Limitations

* The suffix composites are **uncalibrated heuristics**: their scales are not
  comparable across objectives and the `earliest_*` tolerances require a
  calibration study before use.
* Fixed-width blocking with `global_min` is late-biased (see above).
* An `ar` terminal cost can absorb a slow deterministic decay as mean
  reversion, so terminal DP may place the start *inside* an exponential
  approach; use a piecewise-`linear`/`poly` prefix with a shorter
  `max_transient_segments`, or the suffix locator, for such records.
* Per-segment likelihoods are unbounded for very short segments: `gaussian`
  (variance → 0) and, on the SSE scale, `l2` with `min_segment_size=1` can
  over-segment noise under `bic`. Set `min_segment_size` (or a larger
  `variance_floor`) when searching over `K`; no default is imposed.
* Runtime is $O(K\,n^2/\text{step}^2)$ for the DP families and
  $O(n^2/\text{step})$ for the suffix locator; use `step` or
  `candidate_indices` for long records. No benchmarks have been run yet.
