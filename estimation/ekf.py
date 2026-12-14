"""nonlinear EKF: own measurements and known applied controls only."""
import numpy as np
from models.vehicle_dynamics import discretize_dynamics


def measurement_matrix(mode):
    if mode == "position_velocity":
        return np.array([[1.0, 0, 0], [0, 1.0, 0]])
    if mode == "position_only":
        return np.array([[1.0, 0, 0]])
    raise ValueError("Unknown measurement mode")


def dynamics_jacobian(state, vehicle, dt):
    return np.array(
        [
            [1.0, dt, 0],
            [
                0,
                1 - 2 * dt * vehicle.drag * state[1] / vehicle.mass,
                dt * vehicle.efficiency / (vehicle.mass * vehicle.radius),
            ],
            [0, 0, 1 - dt / vehicle.tau],
        ]
    )


def observability_matrix(state, vehicle, dt, mode):
    A = dynamics_jacobian(state, vehicle, dt)
    C = measurement_matrix(mode)
    return np.vstack((C, C @ A, C @ A @ A))


def validate_covariance(matrix, size, name, positive=False):
    matrix = np.asarray(matrix, dtype=float)
    if (
        matrix.shape != (size, size)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix, matrix.T, atol=1e-12)
    ):
        raise ValueError(f"Invalid {name} shape/symmetry/finiteness")
    eig = np.linalg.eigvalsh(matrix)
    if eig.min() < -1e-10 or (positive and eig.min() <= 0):
        raise ValueError(f"{name} not positive (semi)definite")
    return (matrix + matrix.T) / 2


class EKF:
    def __init__(
        self,
        mean,
        covariance,
        vehicle,
        dt,
        Q,
        R,
        mode="position_velocity",
        initial_error_bound=None,
        process_bound=None,
        measurement_bound=None,
        velocity_domain=(0.0, 40.0),
    ):
        self.mean = np.asarray(mean, dtype=float).reshape(3).copy()
        if not np.isfinite(self.mean).all():
            raise ValueError("Invalid prior mean")
        self.C = measurement_matrix(mode)
        self.vehicle = vehicle
        self.dt = dt
        self.P = validate_covariance(covariance, 3, "P0")
        self.Q = validate_covariance(Q, 3, "Q")
        self.R = validate_covariance(R, len(self.C), "R", positive=True)
        self.velocity_domain = tuple(velocity_domain)
        lo, hi = self.velocity_domain
        if not np.isfinite([lo, hi]).all() or lo >= hi:
            raise ValueError("Invalid domain")
        self.bound = (
            None
            if initial_error_bound is None
            else np.asarray(initial_error_bound, dtype=float).reshape(3).copy()
        )
        self.process_bound = (
            None
            if process_bound is None
            else np.asarray(process_bound, dtype=float).reshape(3)
        )
        self.measurement_bound = (
            None
            if measurement_bound is None
            else np.asarray(measurement_bound, dtype=float).reshape(len(self.C))
        )
        if self.bound is not None:
            for a in (self.bound, self.process_bound, self.measurement_bound):
                if a is None or not np.isfinite(a).all() or (a < 0).any():
                    raise ValueError("Invalid deterministic bound")
        self.domain_ok = lo <= self.mean[1] <= hi
        self.last = None

    def predict(self, applied_control):
        A = dynamics_jacobian(self.mean, self.vehicle, self.dt)
        self.mean = discretize_dynamics(
            self.mean, applied_control, self.vehicle, self.dt
        )
        self.P = validate_covariance(A @ self.P @ A.T + self.Q, 3, "predicted P")
        if self.bound is not None:
            p = self.vehicle
            lo, hi = self.velocity_domain
            a = max(
                abs(1 - 2 * self.dt * p.drag * lo / p.mass),
                abs(1 - 2 * self.dt * p.drag * hi / p.mass),
            )
            M = np.array(
                [
                    [1, self.dt, 0],
                    [0, a, self.dt * p.efficiency / (p.mass * p.radius)],
                    [0, 0, abs(1 - self.dt / p.tau)],
                ]
            )
            self.bound = M @ self.bound + self.process_bound
        self.domain_ok = (
            self.domain_ok
            and self.velocity_domain[0] <= self.mean[1] <= self.velocity_domain[1]
        )

    def update(self, measurement):
        y = np.asarray(measurement, dtype=float).reshape(len(self.C))
        if not np.isfinite(y).all():
            raise ValueError("Nonfinite sensor measurement")
        innovation = y - self.C @ self.mean
        S = self.C @ self.P @ self.C.T + self.R
        K = np.linalg.solve(S, self.C @ self.P).T
        self.mean = self.mean + K @ innovation
        I_KC = np.eye(3) - K @ self.C
        self.P = validate_covariance(
            I_KC @ self.P @ I_KC.T + K @ self.R @ K.T, 3, "posterior P"
        )
        if self.bound is not None:
            self.bound = np.abs(I_KC) @ self.bound + np.abs(K) @ self.measurement_bound
        self.domain_ok = (
            self.domain_ok
            and self.velocity_domain[0] <= self.mean[1] <= self.velocity_domain[1]
        )
        self.last = dict(
            innovation=innovation.copy(),
            innovation_covariance=S.copy(),
            gain=K.copy(),
            nis=float(innovation @ np.linalg.solve(S, innovation)),
            covariance_min_eigenvalue=float(np.linalg.eigvalsh(self.P).min()),
        )
        return self.mean.copy()
