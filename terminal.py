"""Nonlinear output-feedback terminal bounds in a Riccati norm.

The bound is conditional on the externally checked posterior error box
and the stated plant and actuator disturbance bounds.
"""
import itertools
import numpy as np
from scipy.linalg import solve_discrete_are
from dataclasses import dataclass


from estimation.ekf import dynamics_jacobian
from models.vehicle_dynamics import equilibrium_torque, discretize_dynamics

DT = 0.1
Q = np.diag([1.0, 1.0, 1e-4])
R = np.array([[0.01]])
PROCESS = np.array([0.0001, 0.0005, 0.005])
EXTRA_MODEL = np.array([1e-6, 1e-5, 1e-4])
ACTUATOR = 0.01
ERROR = np.array([0.025, 0.02, 0.75])
SIGNS = np.array(list(itertools.product((-1.0, 1.0), repeat=3)))


@dataclass(frozen=True)
class Terminal:
    vehicle: object
    reference: np.ndarray
    A: np.ndarray
    B: np.ndarray
    K: np.ndarray
    P: np.ndarray
    W: np.ndarray
    radius: float
    extents: np.ndarray
    contraction: float
    disturbance_radius: float
    nonlinear_radius: float
    input_extent: float
    invariant_slack: float
    dare_residual: float
    lyapunov_residual: float

    def reference_at(self, steps):
        return self.reference + np.array([DT * steps * self.reference[1], 0.0, 0.0])

    def contains(self, estimate, lower, upper, steps):
        if np.any(lower < -ERROR) or np.any(upper > ERROR):
            return False
        corners = (
            np.where(SIGNS > 0, upper, lower) + estimate - self.reference_at(steps)
        )
        return (
            float(np.max(np.linalg.norm(corners @ self.W.T, axis=1)))
            <= self.radius - 1e-10
        )

    def command(self, estimate, steps):
        return float(
            self.reference[2] - (self.K @ (estimate - self.reference_at(steps))).item()
        )


def design(vehicle, limits, position, velocity):
    ref = np.array([position, velocity, equilibrium_torque(velocity, vehicle)])
    A = dynamics_jacobian(ref, vehicle, DT)
    B = np.array([[0.0], [0.0], [DT / vehicle.tau]])
    P = solve_discrete_are(A, B, Q, R)
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    closed = A - B @ K
    W = np.linalg.cholesky(P).T
    inv = np.linalg.inv(W)
    rho = np.linalg.norm(W @ closed @ inv, 2)
    row = np.linalg.norm(inv, axis=1)
    nonlinear = np.linalg.norm(W[:, 1]) * DT * vehicle.drag / vehicle.mass * row[1] ** 2
    projected = (SIGNS * ERROR) @ K.T
    w = SIGNS * (PROCESS + EXTRA_MODEL)
    shifts = -projected[:, 0, None] + np.array([-ACTUATOR, ACTUATOR])
    corners = (w[:, None, None, :] + shifts[None, :, :, None] * B[:, 0]).reshape(-1, 3)
    additive = float(np.max(np.linalg.norm(corners @ W.T, axis=1)))
    input_error = float((np.abs(K) @ ERROR).item()) + ACTUATOR
    input_row = np.linalg.norm(K @ inv)
    room = min(ref[2] - limits[0], limits[1] - ref[2])
    cap = min(
        velocity / row[1],
        (40 - velocity) / row[1],
        room / row[2],
        (room - input_error) / input_row,
    )
    if cap <= 0:
        raise ValueError("physical_terminal_domain_empty")
    roots = np.roots([nonlinear, rho - 1, additive])
    candidates = np.geomspace(max(cap * 1e-6, 1e-10), cap * 0.99, 200)
    if np.isreal(roots).all():
        candidates = np.r_[candidates, np.mean(roots.real)]
    valid = [
        r
        for r in candidates
        if 0 < r <= cap * 0.99 and (1 - rho) * r - nonlinear * r * r - additive > 1e-9
    ]
    if not valid:
        raise ValueError("induced_norm_invariance_not_certified")
    # Choose a small positively invariant set, with a numerical margin.
    r = min(valid)
    slack = (1 - rho) * r - nonlinear * r * r - additive
    dare = A.T @ P @ A - P - A.T @ P @ B @ K + Q
    lyap = closed.T @ P @ closed - P + Q + K.T @ R @ K
    assert (
        np.max(
            np.abs(
                discretize_dynamics(ref, ref[2], vehicle, DT)
                - np.array([position + DT * velocity, velocity, ref[2]])
            )
        )
        < 1e-9
    )
    return Terminal(
        vehicle,
        ref,
        A,
        B,
        K,
        P,
        W,
        float(r),
        row * r,
        rho,
        additive,
        nonlinear,
        float(input_row * r + input_error),
        float(slack),
        float(np.max(abs(dare))),
        float(np.max(abs(lyap))),
    )


def joint_lower(sets, leader_positions):
    gaps = []
    for k, leader in enumerate(leader_positions):
        p = np.array([t.reference_at(k)[0] for t in sets])
        e = np.array([t.extents[0] for t in sets])
        gaps.append(np.r_[leader, p[:-1] - e[:-1]] - p - e)
    return np.array(gaps)
