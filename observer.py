"""Signed enclosure around the unchanged nonlinear EKF mean."""
import numpy as np
from estimation.ekf import EKF, dynamics_jacobian


def interval_image(matrix_lower, matrix_upper, lower, upper):
    products = np.stack(
        [
            matrix * bound
            for matrix in (matrix_lower, matrix_upper)
            for bound in (lower, upper)
        ]
    )
    return products.min(axis=0).sum(axis=1), products.max(axis=0).sum(axis=1)


class SignedObserver:
    def __init__(
        self,
        ekf: EKF,
        lower,
        upper,
        process_lower,
        process_upper,
        measurement_lower,
        measurement_upper,
    ):
        self.ekf = ekf
        self.lower, self.upper = self._limits(lower, upper, 3)
        self.process = self._limits(process_lower, process_upper, 3)
        self.measurement = self._limits(
            measurement_lower, measurement_upper, len(ekf.C)
        )
        self.last_applied_input = None
        self.ready = self._in_domain()

    @staticmethod
    def _limits(lower, upper, size):
        a, b = [np.asarray(x, dtype=float).reshape(size).copy() for x in (lower, upper)]
        if not np.isfinite([a, b]).all() or np.any(a > b):
            raise ValueError("invalid_error_interval")
        return a, b

    def _in_domain(self):
        center = self.ekf.mean[1]
        lo, hi = self.ekf.velocity_domain
        return (
            np.isfinite(self.ekf.mean).all()
            and lo <= center <= hi
            and lo <= center + self.lower[1] <= center + self.upper[1] <= hi
        )

    def step(self, applied_input, measurement):
        if not self.ready or not np.isfinite(applied_input):
            raise ValueError("observer_not_ready_or_invalid_applied_input")
        y = np.asarray(measurement, dtype=float).reshape(len(self.ekf.C))
        if not np.isfinite(y).all():
            raise ValueError("invalid_measurement")
        x, dt, p = self.ekf.mean.copy(), self.ekf.dt, self.ekf.vehicle
        a = dynamics_jacobian(x, p, dt)
        lo, hi = a.copy(), a.copy()
        # Exact drag secant: F(v+e)-F(v) has coefficient
        # 1 - dt*d*(2*v+e) on the signed velocity error.
        d = dt * p.drag / p.mass
        lo[1, 1] -= d * self.upper[1]
        hi[1, 1] -= d * self.lower[1]
        low, high = interval_image(lo, hi, self.lower, self.upper)
        prior = low + self.process[0], high + self.process[1]
        self.ekf.predict(float(applied_input))
        estimate = self.ekf.update(y)
        k = self.ekf.last["gain"]
        correction = np.eye(3) - k @ self.ekf.C
        a, b = interval_image(correction, correction, *prior)
        c, d = interval_image(-k, -k, *self.measurement)
        self.lower, self.upper = self._limits(a + c, b + d, 3)
        self.last_applied_input = float(applied_input)
        self.ready = self._in_domain()
        return estimate
