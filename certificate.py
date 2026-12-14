"""Moving terminal set certificates."""

import time
from functools import lru_cache
import numpy as np
from scipy.linalg import solve_discrete_are
from terminal import (
    DT,
    Q,
    R as INPUT_WEIGHT,
    ERROR,
    PROCESS,
    EXTRA_MODEL,
    ACTUATOR,
    SIGNS,
    dynamics_jacobian,
    equilibrium_torque,
    discretize_dynamics,
)
from config.parameters import load_parameters

P = load_parameters()


@lru_cache(maxsize=30000)
def individual(j, speed, wide=False):
    start = time.perf_counter_ns()
    v = P.vehicle(j)
    limits = P.bounds(j)
    error = np.array([0.13, 0.04, 0.35]) if wide else ERROR
    ref = np.array([0.0, speed, equilibrium_torque(speed, v)])
    room = min(ref[2] - limits[0], limits[1] - ref[2])
    eq = np.max(abs(discretize_dynamics(ref, ref[2], v, DT) - ref - [DT * speed, 0, 0]))
    e = time.perf_counter_ns()
    timing = {
        "equilibrium_ns": e - start,
        "dare_ns": 0,
        "lyapunov_ns": 0,
        "inclusion_ns": 0,
    }
    if not 0 <= speed <= 40 or room < 0 or eq >= 1e-9:
        return None, "equilibrium_or_domain", timing
    A = dynamics_jacobian(ref, v, DT)
    B = np.array([[0.0], [0.0], [DT / v.tau]])
    try:
        M = solve_discrete_are(A, B, Q, INPUT_WEIGHT)
        K = np.linalg.solve(INPUT_WEIGHT + B.T @ M @ B, B.T @ M @ A)
        W = np.linalg.cholesky(M).T
        V = np.linalg.inv(W)
    except (ValueError, np.linalg.LinAlgError):
        return None, "dare_or_factorization", timing
    d = time.perf_counter_ns()
    timing["dare_ns"] = d - e
    cl = A - B @ K
    eigen = max(abs(np.linalg.eigvals(cl)))
    lyap = np.max(abs(cl.T @ M @ cl - M + Q + K.T @ INPUT_WEIGHT @ K))
    fd = np.column_stack(
        [
            (
                discretize_dynamics(ref + np.eye(3)[i] * 1e-4, ref[2], v, DT)
                - discretize_dynamics(ref - np.eye(3)[i] * 1e-4, ref[2], v, DT)
            )
            / 2e-4
            for i in range(3)
        ]
    )
    l = time.perf_counter_ns()
    timing["lyapunov_ns"] = l - d
    if eigen >= 1 or lyap >= 1e-7 or np.max(abs(fd - A)) >= 1e-7:
        return None, "linearization_or_lyapunov", timing
    rho = np.linalg.norm(W @ cl @ V, 2)
    row = np.linalg.norm(V, axis=1)
    c = np.linalg.norm(W[:, 1]) * DT * v.drag / v.mass * row[1] ** 2
    shifts = -((SIGNS * error) @ K.T)[:, 0, None] + np.array([-ACTUATOR, ACTUATOR])
    w = SIGNS * (PROCESS + EXTRA_MODEL)
    points = (w[:, None, None, :] + shifts[None, :, :, None] * B[:, 0]).reshape(-1, 3)
    add = np.linalg.norm(points @ W.T, axis=1).max()
    input_error = (abs(K) @ error).item() + ACTUATOR
    kr = np.linalg.norm(K @ V)
    cap = min(
        speed / row[1], (40 - speed) / row[1], room / row[2], (room - input_error) / kr
    )
    if cap <= 0:
        return (
            None,
            "physical_terminal_domain_empty",
            dict(timing, inclusion_ns=time.perf_counter_ns() - l),
        )
    roots = np.roots([c, rho - 1, add])
    grid = np.geomspace(max(cap * 1e-6, 1e-10), cap * 0.99, 200)
    if np.isreal(roots).all():
        grid = np.r_[grid, np.mean(roots.real)]
    slack = lambda r: (1 - rho) * r - c * r * r - add
    valid = [r for r in grid if 0 < r <= cap * 0.99 and slack(r) > 1e-9]
    timing["inclusion_ns"] = time.perf_counter_ns() - l
    if not valid:
        return None, "induced_norm_invariance_not_certified", timing
    r = min(valid)
    return (
        dict(
            ref=ref,
            A=A,
            B=B,
            K=K,
            P=M,
            W=W,
            radius=r,
            extent=row * r,
            error=error,
            disturbance=add,
            remainder=c,
            invariant_slack=slack(r),
            rho=rho,
            input_extent=kr * r + input_error,
            lyapunov_residual=lyap,
            spectral_radius=eigen,
        ),
        "",
        timing,
    )


def box_member(c, estimate, lower, upper, reference):
    corners = np.where(SIGNS > 0, upper, lower) + estimate - reference
    return bool(
        np.max(np.linalg.norm(corners @ c["W"].T, axis=1)) <= c["radius"] - 1e-10
    )


def joint(sets, terminal, leader):
    if len(leader) < 2 or len(sets) != 7 or any(s is None for s in sets):
        return None
    p = terminal[:, 0] + DT * np.arange(len(leader))[:, None] * terminal[:, 1]
    support = np.array([s["extent"][0] for s in sets])
    return np.column_stack((leader, p[:, :-1] - support[:-1])) - p - support
