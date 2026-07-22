# Efficiency-Aware FOI Objective Design

**Status:** Approved design  
**Date:** 2026-07-22

## Goal

Add physically interpretable, incident-power-normalized objectives that improve
absolute diffraction efficiency without treating efficiency alone as success.
Preserve native FOI and RSS behavior, analytic gradients, and support for the
SciPy, PyTorch, and slmsuite optimization paths.

## Baseline and normalization issue

Let the near-field complex amplitude be

\[
\psi_j = a_j e^{i\theta_j},
\]

and let a unitary FFT produce far-field amplitude \(\Psi\) and intensity

\[
I_i = |\Psi_i|^2.
\]

The incident power is

\[
P_{\mathrm{inc}} = \sum_j |a_j|^2.
\]

Because propagation is unitary,

\[
\sum_i I_i = P_{\mathrm{inc}}.
\]

Repository apertures are currently L2-normalized, so \(P_{\mathrm{inc}}=1\).
New objectives will nevertheless calculate it explicitly rather than relying on
that convention.

Native FOI minimizes negative cosine similarity:

\[
L_{\mathrm{FOI}} = -C(I,T)
= -\left\langle \frac{I}{\lVert I\rVert_2},
                       \frac{T}{\lVert T\rVert_2}\right\rangle.
\]

Its intensity derivative is

\[
\frac{\partial L_{\mathrm{FOI}}}{\partial I}
= \frac{-\widetilde T-L_{\mathrm{FOI}}\widetilde I}
       {\lVert I\rVert_2}.
\]

FOI is invariant to scaling \(I\) independently of incident power. It strongly
rewards spatial fidelity, uniformity, and resolved spots, but diffuse background
can contain substantial total power while contributing little to
\(\lVert I\rVert_2\). This permits high-fidelity, low-efficiency solutions.

Native RSS uses a unit-sum target and assumes unit incident power:

\[
L_{\mathrm{RSS}}=\sum_i(I_i-q_i)^2,
\qquad q=\frac{T}{\sum_iT_i}.
\]

More generally, its incident-normalized form is

\[
L_{\mathrm{RSS}}=\sum_i\left(\frac{I_i}{P_{\mathrm{inc}}}-q_i\right)^2.
\]

Thus RSS already accounts for incident power under the repository's energy
normalization. Its limitation is different: it conflates pattern matching with a
target that assigns all normalized power to ideal target pixels.

## Target and guard regions

Useful target power is measured on the deduplicated union \(R\) of square spot
windows. Each window uses the existing half-window convention. A pixel covered by
multiple windows contributes once to union efficiency.

For spot-uniformity calculations, \(R\) is partitioned into disjoint regions
\(R_k\), one per spot. Overlapping pixels are assigned to the nearest spot center;
distance ties use the lowest stable spot index. Region construction stamps each
local window, so construction costs \(O(Kw^2)\) rather than \(O(K^2)\), where
\(K\) is spot count and \(w\) is window width.

A local guard region \(G\) is the union of windows with twice the target
half-width, excluding \(R\). It measures nearby background and sidelobes without
duplicating the global out-of-region quantity \(1-\eta_R\).

Regions are stored as sparse flat indices. Spot labels are stored only for union
pixels. No full-grid Boolean masks or full-grid label maps are retained.

## Candidate 1: incident-power-normalized overlap

Normalize target weights to unit sum:

\[
q=\frac{T}{\sum_iT_i}.
\]

Define

\[
L_{\mathrm{IPO}}=-\sum_i q_i\frac{I_i}{P_{\mathrm{inc}}}.
\]

Its derivative is

\[
\frac{\partial L_{\mathrm{IPO}}}{\partial I_i}
=-\frac{q_i}{P_{\mathrm{inc}}}.
\]

This objective directly rewards incident power at target locations. It is
invariant when the entire optical field and \(P_{\mathrm{inc}}\) scale together,
but it responds to phase-driven redistribution at fixed incident power. It can
favor a subset of bright spots and is sensitive to single-pixel target sampling,
so it is an ablation baseline rather than the recommended default.

Stability requirements: \(P_{\mathrm{inc}}>0\) and \(\sum_iT_i>0\).

## Candidate 2: efficiency-aware FOI

Define union efficiency

\[
\eta_R=\frac{\sum_{i\in R}I_i}{P_{\mathrm{inc}}}.
\]

The full dimensionless loss may be written

\[
(1-C)+\lambda_\eta(1-\eta_R).
\]

Dropping constants gives the implemented loss

\[
L_{\mathrm{EFOI}}=L_{\mathrm{FOI}}-\lambda_\eta\eta_R.
\]

Its derivative is

\[
\frac{\partial L_{\mathrm{EFOI}}}{\partial I_i}
=\frac{\partial L_{\mathrm{FOI}}}{\partial I_i}
-\frac{\lambda_\eta}{P_{\mathrm{inc}}}\mathbf 1_R(i).
\]

FOI remains the pattern-shape judge. \(\eta_R\) is an independent power
accountant. Neither term can hide the other's failure through self-normalization.
All terms are dimensionless, \(\lambda_\eta=0\) exactly recovers FOI, and
\(\lambda_\eta\) has a direct interpretation as the tradeoff between cosine
fidelity and a unit change in efficiency.

This is the recommended primary objective. It adds one region reduction and one
indexed derivative update, with no extra FFT.

Stability requirements: FOI's intensity and target norms must be nonzero;
\(P_{\mathrm{inc}}>0\); \(R\) must be nonempty; \(\lambda_\eta\ge0\).

## Candidate 3: decomposed multi-objective loss

Let normalized spot powers be

\[
p_k=\frac{\sum_{i\in R_k}I_i}{P_{\mathrm{inc}}},
\qquad
\mu=\frac{1}{K}\sum_kp_k.
\]

Define regularized relative variance

\[
A=\frac{1}{K}\sum_k(p_k-\mu)^2,
\qquad
U=\frac{A}{\mu^2+\epsilon_u^2}.
\]

Define guard power

\[
\eta_G=\frac{\sum_{i\in G}I_i}{P_{\mathrm{inc}}}.
\]

The loss is

\[
L_{\mathrm{MULTI}}
=L_{\mathrm{FOI}}-\lambda_\eta\eta_R
+\lambda_uU+\lambda_b\eta_G.
\]

With \(D=\mu^2+\epsilon_u^2\), the uniformity derivative is

\[
\frac{\partial U}{\partial p_j}
=\frac{2\left[(p_j-\mu)D-\mu A\right]}{KD^2}.
\]

For \(i\in R_j\),

\[
\frac{\partial U}{\partial I_i}
=\frac{1}{P_{\mathrm{inc}}}\frac{\partial U}{\partial p_j}.
\]

The guard derivative adds \(\lambda_b/P_{\mathrm{inc}}\) on \(G\). The full
gradient is analytic. This formulation separately controls fidelity, useful
power, spot uniformity, and nearby background. Its cost is weight tuning and a
more complicated optimization landscape.

The default \(\epsilon_u\) is \(10^{-12}\) in dimensionless incident-power
units and remains configurable. If all spot powers vanish, \(U=0\) with zero
uniformity gradient; the efficiency term supplies the direction toward the
target region.

## Minimum-efficiency constraint

An exact formulation is

\[
\min_\theta L_{\mathrm{shape}}(\theta)
\quad\text{subject to}\quad
\eta_R(\theta)\ge\eta_{\min}.
\]

SciPy CG, PyTorch Adam, and slmsuite's optimizer do not share a constrained
optimizer interface, so this is not part of the first implementation. A portable
approximation is the squared hinge

\[
L_{\mathrm{constraint}}
=\rho\max(0,\eta_{\min}-\eta_R)^2.
\]

Below the threshold, its intensity derivative is

\[
-2\rho(\eta_{\min}-\eta_R)\frac{\mathbf 1_R}{P_{\mathrm{inc}}};
\]

above the threshold it is zero. The benchmark report will discuss this option,
but implementation is deferred unless EFOI weight sweeps show that a threshold
form is needed.

## Public interface and module design

Create a deep `foitweezers.objectives` module. Its interface exposes region and
configuration builders while hiding normalization, ordering, sparse indexing,
stability validation, intensity losses, and intensity derivatives.

```python
regions = build_target_regions(
    target.shape,
    positions,
    half_window,
)

objective_config = ObjectiveConfig(
    regions=regions,
    efficiency_weight=0.25,
)

phase = design_cgh(
    target,
    amp,
    oversample,
    method="EFOI",
    objective_config=objective_config,
)
```

`method` remains the objective selector. `objective_config` carries masks,
weights, and numerical constants. Native calls remain unchanged:

```python
design_cgh(target, amp, oversample, method="FOI")
design_cgh(target, amp, oversample, method="RSS")
```

Supported method names become `FOI`, `RSS`, `IPO`, `EFOI`, and `MULTI`.
`EFOI` and `MULTI` require `objective_config`. Missing or incompatible
configuration raises a clear error before optimization.

The optimization data flow remains:

1. Construct the phase-only near field.
2. Perform one forward FFT.
3. Compute intensity.
4. Evaluate scalar objective and analytic \(\partial L/\partial I\).
5. Use the existing inverse-FFT chain rule for \(\partial L/\partial\theta\).

SciPy uses the analytic gradient. PyTorch evaluates the same terms with tensor
operations and autograd. slmsuite uses thin `torch.nn.Module` adapters carrying
the same objective configuration.

## Metrics

Add explicit metrics without changing the legacy `efficiency` function:

- `union_efficiency`: deduplicated power on \(R\) divided by incident power.
- `target_region_power`: unnormalized power on \(R\).
- `disjoint_spot_powers`: powers from regions \(R_k\).
- `disjoint_uniformity`: relative standard deviation of disjoint spot powers.
- `guard_power`: power on \(G\) divided by incident power.
- `out_of_region_power`: \(1-\eta_R\) under the unitary forward model.

Every optimized result also receives native FOI and native RSS costs, existing VP
ratio, existing windowed uniformity, and existing efficiency for compatibility.

## Reproducible benchmark

Create `scripts/benchmark_efficiency_objectives.py` with this default matrix:

- SLM mask: \(48\times48\).
- Oversampling: 4, giving a \(192\times192\) far field.
- Square arrays: \(3\times3\), \(5\times5\), and \(7\times7\).
- Spacings: 1.6, 1.8, and 2.5 coarse pixels.
- Seeds: 0, 1, and 2.
- Budget: 60 SciPy-CG iterations per run.
- Illumination: the same Gaussian field for every method.

Methods and ablations:

- Native FOI.
- Native RSS.
- IPO.
- EFOI with \(\lambda_\eta\in\{0.05,0.1,0.25,0.5,1.0\}\).
- MULTI with \(\lambda_\eta=0.25\),
  \(\lambda_u\in\{0,0.01,0.05\}\), and
  \(\lambda_b\in\{0,0.05,0.1\}\), evaluating all nine combinations.
- RSS-to-EFOI staged optimization with 20 RSS iterations followed by 40 EFOI
  iterations at \(\lambda_\eta=0.25\), preserving the 60-iteration total budget.

Each case constructs one initial phase per seed and passes an explicit copy to
every method. Targets, incident fields, stopping rules, and total budgets are
identical. SciPy line searches may use different numbers of function evaluations,
so iterations, function evaluations, estimated FFT counts, and wall time are all
reported.

Each run executes in a child process to isolate CPU peak-memory measurement.
PyTorch records framework GPU peak memory when CUDA is available.

Generated artifacts:

```text
outputs/efficiency_benchmark/
  results.csv
  manifest.json
  summary.md
  efficiency_vs_foi.png
  efficiency_vs_uniformity.png
  efficiency_vs_vp.png
  convergence.png
  runtime_memory.png
```

`outputs/` remains regenerable and gitignored. The manifest records command-line
arguments, package versions, platform, timestamp, and git commit.

## Scaling

Let \(N\) be SLM side length, \(s\) the oversampling factor, and \(M=sN\) the
far-field side length. All phase-gradient objectives retain one forward and one
inverse \(M\times M\) FFT:

\[
\text{time}=O(M^2\log M),\qquad \text{memory}=O(M^2).
\]

Additional work is:

- IPO: \(O(K)\) sparse target overlap plus the existing full derivative array.
- EFOI: \(O(A_R)\) union reduction and indexed derivative update.
- MULTI: \(O(A_R+A_G+K)\) region reductions and indexed updates.

Here \(A_R\) and \(A_G\) are target and guard pixel counts. No formulation adds
an FFT, a dense pixel-to-spot matrix, or pairwise operations over all SLM pixels.
For fixed spot count and physical window size, new work remains below the
FFT-dominated cost. If spot count grows with available far-field area, region work
can approach \(O(M^2)\) but not exceed the existing asymptotic memory class.

At the repository's full scale, \(N=1200\), \(s=10\), and \(M=12000\). A full
Boolean mask would cost 144 MB, an `int32` label grid 576 MB, and one `float64`
grid about 1.15 GB. Sparse region storage avoids the first two full-grid costs.
The dominant memory remains complex FFT work arrays and far-field intensity.

## Verification

Development follows red-green-refactor. Tests cover:

1. Union deduplication and deterministic nearest-spot assignment.
2. Incident-power calculation and global optical-power scaling invariance.
3. Intensity-level finite-difference gradients for IPO, EFOI, and MULTI.
4. Full phase-level finite-difference gradients through FFT propagation.
5. NumPy analytic gradients against PyTorch autodiff.
6. SciPy, PyTorch, and slmsuite smoke tests when dependencies are installed.
7. Native FOI/RSS regression values and unchanged legacy calls.
8. Empty targets, empty regions, zero incident power, negative weights, invalid
   labels, shape mismatches, and uniformity small-denominator behavior.
9. Benchmark smoke generation with reduced mask, cases, seeds, and iterations.

## Decision and interpretation

EFOI is the recommended default experiment because it cleanly separates pattern
shape from incident-power delivery, exactly recovers FOI at zero weight, keeps an
analytic gradient, adds no FFT, and introduces one interpretable tradeoff weight.

MULTI supplements EFOI when explicit uniformity or local-background control is
needed. IPO remains a power-focused ablation. Native FOI and RSS remain supported
baselines. RSS-to-EFOI is evaluated as a refinement schedule, not given extra
optimizer budget.

No method will be recommended from diffraction efficiency alone. Selection uses
Pareto behavior across efficiency, FOI fidelity, RSS cost, uniformity, VP ratio,
guard power, convergence, seed sensitivity, runtime, and memory.

## Limitations

- Small-mask results do not establish behavior at \(1200\times1200\).
- Square integration windows approximate fitted physical spot areas.
- Scalar Fraunhofer propagation omits vector-Debye focal effects.
- Objective weights may need recalibration across array density and aberrations.
- SciPy CG and PyTorch/slmsuite Adam have different convergence dynamics.
- Continuous-phase simulation does not establish performance after SLM
  quantization, calibration error, or measured aberration.
- Full-scale conclusions require GPU runs, more seeds, phase quantization,
  realistic aberrations, and experimentally grounded spot fitting.

## Acceptance criteria

- Existing FOI/RSS calls and tests remain valid.
- New analytic gradients pass finite-difference and autodiff checks.
- All supported backends accept new objectives or fail with dependency-specific,
  explicit errors.
- Benchmark regenerates declared tables and plots from one documented command.
- Report includes objective definitions, normalization interpretation, scaling,
  Pareto analysis, recommendation, and full-scale limitations.
