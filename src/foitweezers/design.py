"""CGH design: minimise the FOI (or RSS) cost over the nearfield phase.

Three backends:

* ``"scipy"`` (default, **faithful** to the paper): true nonlinear conjugate
  gradient via :func:`scipy.optimize.minimize(method="CG")` using the analytic
  gradient (Hamamatsu p5). Runs on CPU, deterministic per seed.
* ``"torch"``: autodiff gradient descent (Adam/LBFGS). Mirrors what slmsuite's
  experimental ``method="CG"`` does internally; useful for GPU runs.
* ``"slmsuite"``: drive ``slmsuite.holography.algorithms.Hologram.optimize(
  method="CG", loss=FOILoss())`` directly. Experimental; GPU-oriented.

Note: slmsuite's ``"CG"`` is gradient descent (Adam by default), not strict
conjugate gradient, so for an exact CGM reproduction prefer ``"scipy"``.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .forward import reproduce_intensity
from .losses import COST_GRAD, prepared_cost_grad
from .objectives import (
    ObjectiveSpec,
    ObjectiveStage,
    prepare_objective,
)

# Scale-aware solver tolerances (see docs/INSIGHTS.md "Large-mask numerical
# stability"). The RSS gradient magnitude shrinks with the farfield grid size
# M = n*oversample (||grad||_2 ~ 1/n^2, max|grad| ~ 1/n^3) because the unit total
# intensity is spread over M^2 pixels. Anchoring tolerances to the *initial*
# gradient instead of an absolute constant keeps convergence size-independent.
CG_GTOL_REL = 1e-6        # CG stops once ||grad||_inf drops this far below its start
ADAM_EPS = 1e-16          # Adam denominator floor; << any large-mask gradient (was 1e-8)


def _relative_gtol(g0_inf, rel=CG_GTOL_REL, floor=1e-300):
    """Scale-aware conjugate-gradient stopping tolerance.

    scipy CG terminates when ``max|grad| < gtol``. A fixed absolute ``gtol`` (the
    old code used ``1e-9``) is blind to problem size: for an SLM mask of n >~ 300
    the RSS gradient *starts* below 1e-9, so CG reports convergence at iteration 0
    and returns the initial random phase (a blank hologram). Anchoring ``gtol`` to
    the initial gradient infinity-norm ``g0_inf`` makes the rule scale-free -- stop
    once the gradient has fallen ``rel`` (~6 orders) below where it began -- while
    ``floor`` keeps a vanishing initial gradient from yielding a zero tolerance.
    """
    return max(float(g0_inf), floor) * rel


def _normalize_target_natural(T_centered, method, xp=np):
    """Convert a centered target intensity to natural ordering with the right norm."""
    T_nat = xp.fft.ifftshift(T_centered)
    if method == "RSS":
        # RSS needs sum-normalised target (matches sum_i I_i == 1).
        s = xp.sum(T_nat)
        if s > 0:
            T_nat = T_nat / s
    # FOI uses its own L2 normalisation internally; leave magnitude as-is.
    return T_nat


def initial_phase(n, seed, xp=np):
    """Uniform random phase in [0, 2pi) (paper's initialisation)."""
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0.0, 2 * np.pi, size=(n, n))
    return xp.asarray(phase)


@dataclass(frozen=True)
class _ResolvedStage:
    objective: ObjectiveSpec
    iterations: int


def _resolve_objective_request(method, objective, stages, iters):
    supplied = sum(
        value is not None for value in (method, objective, stages)
    )
    if supplied > 1:
        raise ValueError(
            "method, objective, and stages are mutually exclusive"
        )
    if stages is not None:
        if iters is not None:
            raise ValueError(
                "stages carry iterations; omit global iters"
            )
        stages = tuple(stages)
        if not stages:
            raise ValueError("stages must be nonempty")
        return tuple(
            _ResolvedStage(stage.objective, stage.iterations)
            for stage in stages
        )
    selected = objective or ObjectiveSpec(base=method or "FOI")
    iterations = 1000 if iters is None else int(iters)
    if iterations < 0:
        raise ValueError("iterations must be nonnegative")
    return (_ResolvedStage(selected, iterations),)


def design_cgh(
    target_centered,
    amp,
    oversample,
    method=None,
    seed=0,
    phase0=None,
    iters=None,
    backend="scipy",
    xp=np,
    return_info=False,
    objective=None,
    stages=None,
    **backend_kwargs,
):
    """Design a phase-only CGH for ``target_centered`` (centered intensity).

    Returns the optimized nearfield phase (n x n), wrapped to [0, 2pi).
    If ``return_info``, also returns a dict with cost history / solver result.
    """
    resolved_stages = _resolve_objective_request(
        method,
        objective,
        stages,
        iters,
    )
    n = amp.shape[0]
    if phase0 is None:
        phase0 = initial_phase(n, seed, xp=xp)
    else:
        phase0 = xp.asarray(phase0)

    stage_infos = []
    phase = phase0
    for stage in resolved_stages:
        spec = stage.objective
        if backend == "scipy":
            prepared = prepare_objective(
                spec,
                target_centered,
                amp,
                oversample,
                "natural",
            )
            phase, stage_info = _design_scipy(
                phase,
                amp,
                prepared,
                oversample,
                stage.iterations,
            )
        elif backend == "torch":
            if any(
                (
                    spec.efficiency_weight,
                    spec.imbalance_weight,
                    spec.guard_weight,
                )
            ):
                raise ValueError(
                    "structured optional terms require SciPy until "
                    "Torch objective integration"
                )
            prepared = prepare_objective(
                spec,
                target_centered,
                amp,
                oversample,
                "natural",
            )
            phase, stage_info = _design_torch(
                phase,
                amp,
                prepared.target,
                oversample,
                spec.base,
                stage.iterations,
                **backend_kwargs,
            )
        elif backend == "slmsuite":
            if any(
                (
                    spec.efficiency_weight,
                    spec.imbalance_weight,
                    spec.guard_weight,
                )
            ):
                raise ValueError(
                    "structured optional terms require SciPy until "
                    "slmsuite objective integration"
                )
            prepare_objective(
                spec,
                target_centered,
                amp,
                oversample,
                "centered",
            )
            phase, stage_info = _design_slmsuite(
                target_centered,
                amp,
                oversample,
                spec.base,
                seed,
                stage.iterations,
                phase0=phase,
                **backend_kwargs,
            )
        else:
            raise ValueError(f"unknown backend {backend!r}.")
        stage_info = dict(stage_info)
        stage_info["objective"] = spec
        stage_info["requested_iterations"] = stage.iterations
        stage_infos.append(stage_info)

    phase = np.mod(phase, 2 * np.pi)
    info = dict(stage_infos[-1])
    info["stages"] = stage_infos
    if backend == "scipy":
        info["nit"] = sum(stage["nit"] for stage in stage_infos)
        info["history"] = [
            value
            for stage in stage_infos
            for value in stage["history"]
        ]
        for name in (
            "objective_gradient_evaluations",
            "forward_ffts",
            "inverse_ffts",
        ):
            info[name] = sum(stage[name] for stage in stage_infos)
    if return_info:
        return phase, info
    return phase


def _design_scipy(phase0, amp, prepared, oversample, iters):
    n = amp.shape[0]
    history = []
    counts = {"objective_gradient_evaluations": 0}
    cache = {
        "x": None,
        "value": None,
        "gradient": None,
        "intensity": None,
    }

    def obj(x):
        if (
            cache["x"] is not None
            and np.array_equal(x, cache["x"])
        ):
            return cache["value"], cache["gradient"]
        value, gradient, intensity = prepared_cost_grad(
            x.reshape(n, n),
            amp,
            prepared,
            oversample,
            xp=np,
            return_intensity=True,
        )
        counts["objective_gradient_evaluations"] += 1
        cache["x"] = x.copy()
        cache["value"] = float(value)
        cache["gradient"] = np.asarray(
            gradient,
            dtype=np.float64,
        ).ravel()
        cache["intensity"] = intensity
        return cache["value"], cache["gradient"]

    def callback(xk):
        history.append(obj(xk)[0])

    x0 = np.asarray(phase0, dtype=np.float64).ravel()
    g0_inf = float(np.abs(obj(x0)[1]).max())
    gtol = _relative_gtol(g0_inf)
    result = minimize(
        obj,
        x0,
        jac=True,
        method="CG",
        callback=callback,
        options={"maxiter": int(iters), "gtol": gtol},
    )
    evaluations = counts["objective_gradient_evaluations"]
    return result.x.reshape(n, n), {
        "final_cost": float(result.fun),
        "nit": int(result.nit),
        "history": history,
        "result": result,
        "gtol": gtol,
        "g0_inf": g0_inf,
        "objective_gradient_evaluations": evaluations,
        "forward_ffts": evaluations,
        "inverse_ffts": evaluations,
    }


def design_cgh_dual(
    target_centered, amp, oversample, method="FOI", seed=0, iters=1000, phase0=None,
):
    """Scipy CG design of ``method`` that records BOTH RSS and FOI cost per iter.

    The optimizer minimizes ``method``'s objective (on that method's own target
    normalization), while the callback evaluates both cost functions every
    iteration as diagnostics. Returns ``(phase, info)`` with ``info`` keys:
    ``final_cost`` (active method), ``nit``, ``rss_history``, ``foi_history``
    (equal-length lists), ``method``.

    scipy-only: it relies on the CG callback for per-iteration history.
    """
    if method not in COST_GRAD:
        raise ValueError(f"unknown method {method!r}; use 'FOI' or 'RSS'.")
    n = amp.shape[0]
    prepared_rss = prepare_objective(
        ObjectiveSpec(base="RSS"),
        target_centered,
        amp,
        oversample,
        "natural",
    )
    prepared_foi = prepare_objective(
        ObjectiveSpec(base="FOI"),
        target_centered,
        amp,
        oversample,
        "natural",
    )
    prepared_active = (
        prepared_rss if method == "RSS" else prepared_foi
    )
    if phase0 is None:
        phase0 = initial_phase(n, seed)
    phase0 = np.asarray(phase0, dtype=np.float64)

    rss_history, foi_history = [], []
    counts = {
        "objective_gradient_evaluations": 0,
        "diagnostic_forward_ffts": 0,
    }
    cache = {
        "x": None,
        "value": None,
        "gradient": None,
        "intensity": None,
    }

    def obj(x):
        if (
            cache["x"] is not None
            and np.array_equal(x, cache["x"])
        ):
            return cache["value"], cache["gradient"]
        value, gradient, intensity = prepared_cost_grad(
            x.reshape(n, n),
            amp,
            prepared_active,
            oversample,
            xp=np,
            return_intensity=True,
        )
        counts["objective_gradient_evaluations"] += 1
        cache["x"] = x.copy()
        cache["value"] = float(value)
        cache["gradient"] = np.asarray(
            gradient,
            dtype=np.float64,
        ).ravel()
        cache["intensity"] = intensity
        return cache["value"], cache["gradient"]

    def cb(xk):
        if (
            cache["x"] is not None
            and np.array_equal(xk, cache["x"])
        ):
            intensity = cache["intensity"]
        else:
            intensity = reproduce_intensity(
                xk.reshape(n, n),
                amp,
                oversample,
                shift=False,
            )
            counts["diagnostic_forward_ffts"] += 1
        rss_history.append(float(prepared_rss.value(intensity)))
        foi_history.append(float(prepared_foi.value(intensity)))

    x0 = phase0.ravel()
    gtol = _relative_gtol(np.abs(obj(x0)[1]).max())
    res = minimize(
        obj, x0, jac=True, method="CG", callback=cb,
        options={"maxiter": int(iters), "gtol": gtol},
    )
    phase = np.mod(res.x.reshape(n, n), 2 * np.pi)
    evaluations = counts["objective_gradient_evaluations"]
    diagnostic = counts["diagnostic_forward_ffts"]
    info = {
        "final_cost": float(res.fun), "nit": int(res.nit),
        "rss_history": rss_history, "foi_history": foi_history, "method": method,
        "objective_gradient_evaluations": evaluations,
        "diagnostic_forward_ffts": diagnostic,
        "forward_ffts": evaluations + diagnostic,
        "inverse_ffts": evaluations,
    }
    return phase, info


def _design_torch(phase0, amp, T_nat, oversample, method, iters, lr=0.1, optimizer="Adam",
                  adam_eps=ADAM_EPS, **_):
    import torch

    from .forward import _embed, _crop  # noqa: F401  (kept for parity / debugging)

    n = amp.shape[0]
    m = n * oversample
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp_t = torch.as_tensor(np.asarray(amp), dtype=torch.float64, device=dev)
    T_t = torch.as_tensor(
        np.array(T_nat, copy=True),
        dtype=torch.float64,
        device=dev,
    )
    phase_t = torch.as_tensor(np.asarray(phase0), dtype=torch.float64, device=dev).clone().requires_grad_(True)

    off = (m - n) // 2

    def loss_fn():
        psi = amp_t * torch.exp(1j * phase_t)
        P = torch.zeros((m, m), dtype=torch.complex128, device=dev)
        P[off:off + n, off:off + n] = psi
        Psi = torch.fft.fft2(P, norm="ortho")
        I = torch.abs(Psi) ** 2
        if method == "FOI":
            Itil = I / torch.linalg.vector_norm(I)
            Ttil = T_t / torch.linalg.vector_norm(T_t)
            return -torch.sum(Itil * Ttil)
        else:  # RSS
            return torch.sum((I - T_t) ** 2)

    opt_class = getattr(torch.optim, optimizer)
    if optimizer == "LBFGS":
        opt = opt_class([phase_t], lr=lr, max_iter=int(iters))

        def closure():
            opt.zero_grad()
            l = loss_fn()
            l.backward()
            return l

        opt.step(closure)
        final = float(loss_fn().detach())
    else:
        # Adam-family optimizers gate the step by sqrt(v)+eps. The default
        # eps=1e-8 is tuned for O(1) ML losses; the large-mask RSS gradient sinks
        # to ~1e-11, where eps swamps sqrt(v) and Adam loses its scale-invariance.
        # Float64 lets us push eps to the noise floor and restore it.
        opt_kwargs = {"lr": lr}
        if "eps" in inspect.signature(opt_class).parameters:
            opt_kwargs["eps"] = adam_eps
        opt = opt_class([phase_t], **opt_kwargs)
        final = None
        for _i in range(int(iters)):
            opt.zero_grad()
            l = loss_fn()
            l.backward()
            opt.step()
            final = float(l.detach())

    phase = phase_t.detach().cpu().numpy()
    return phase, {"final_cost": final}


def _design_slmsuite(target_centered, amp, oversample, method, seed, iters,
                     phase0=None, optimizer="Adam", lr=0.1, adam_eps=ADAM_EPS, **_):
    """Best-effort adapter onto slmsuite's experimental CG path (GPU-oriented).

    slmsuite's ``optimize_cg`` calls ``optimizer.step()`` without a closure, so
    closure-only optimizers (LBFGS) are unsupported here; Adam is the default and
    matches slmsuite's own CG configuration.
    """
    from slmsuite.holography.algorithms import Hologram
    from .losses import TORCH_LOSSES

    n = amp.shape[0]
    m = n * oversample
    # slmsuite target is an amplitude on the (centered) farfield grid of shape m x m.
    target_amp = np.sqrt(np.asarray(target_centered, dtype=np.float64))
    target_amp = np.pad(  # ensure m x m
        target_amp,
        [(0, m - target_amp.shape[0]), (0, m - target_amp.shape[1])],
        mode="constant",
    ) if target_amp.shape[0] < m else target_amp

    if phase0 is None:
        phase0 = initial_phase(n, seed)
    phase0 = np.asarray(phase0, dtype=np.float64)
    holo = Hologram(target=target_amp, amp=np.asarray(amp), phase=phase0, slm_shape=(n, n), dtype=np.float64)
    # Scale-aware Adam eps (see _design_torch): keep the eps gate below the
    # large-mask RSS gradient so Adam stays scale-invariant.
    opt_kwargs = {"lr": lr}
    if optimizer.startswith("Adam") or optimizer in ("NAdam", "RAdam", "Adamax"):
        opt_kwargs["eps"] = adam_eps
    holo.optimize(
        method="CG",
        maxiter=int(iters),
        loss=TORCH_LOSSES[method](),
        optimizer=optimizer,
        optimizer_kwargs=opt_kwargs,
        verbose=False,
    )
    holo_phase = holo.phase
    if hasattr(holo_phase, "get"):  # cupy array on GPU backend
        holo_phase = holo_phase.get()
    phase = np.asarray(holo_phase)
    return phase, {"final_cost": holo.flags.get("loss_result")}
