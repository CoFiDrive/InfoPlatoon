"""Constraint tightening with epoch-aligned prediction tubes."""
from dataclasses import dataclass


import time
import numpy as np

import engine as E
from feedback import PROCESS
from remote_tube import tube
from observer import interval_image
from estimation.ekf import dynamics_jacobian


@dataclass
class RobustPredictionTube:
    nominal_state: np.ndarray
    lower_error: np.ndarray
    upper_error: np.ndarray
    absolute_epoch: np.ndarray
    source_id: int
    prediction_age: int
    commitment_status: str
    valid: bool

    def __post_init__(self):
        n = len(self.absolute_epoch)
        if (
            any(
                np.shape(a) != (n, 3) or not np.isfinite(a).all()
                for a in (self.nominal_state, self.lower_error, self.upper_error)
            )
            or np.any(self.lower_error > self.upper_error)
            or not np.all(np.diff(self.absolute_epoch) == 1)
        ):
            raise ValueError("invalid_prediction_tube")


def remote(packet, vehicle, limits, epoch):
    base = packet["prediction_base_step"]
    age = epoch - base
    if age < 0:
        raise ValueError("future_packet")
    arrays = tube(packet, vehicle, limits, (-PROCESS, PROCESS * 0.8), age + 20)
    return RobustPredictionTube(
        *(a[age:] for a in arrays),
        np.arange(epoch, epoch + 21),
        packet["sender_id"],
        age,
        "uncommitted",
        True
    )


def local_errors(vehicle, lower, upper):
    # True and nominal velocities are each in [0,40]. Their secant
    # coefficient then lies in the following state-independent interval.
    a = dynamics_jacobian(np.zeros(3), vehicle, 0.1)
    b = a.copy()
    a[1, 1] -= 80 * 0.1 * vehicle.drag / vehicle.mass
    lows, highs = [np.array(lower)], [np.array(upper)]
    for _ in range(20):
        l, h = interval_image(a, b, lows[-1], highs[-1])
        lows.append(l - PROCESS)
        highs.append(h + PROCESS * 0.8)
    return np.array(lows), np.array(highs)


class Tightened(E.UniformSolver):
    def __init__(self, j, senders, params):
        super().__init__(j, senders, params)
        self.params = params
        ca = E.ca
        u = ca.SX.sym("u", 20)
        z = ca.SX.sym("packed", 3 + 3 + 42 * (2 + len(senders)) + len(senders))
        states = E.symbolic_prediction(z[:3], u, self.v, 0.1, 20)
        g = ca.vertcat(self.gfun(u, z), states[:, 2])
        f = self.fun(u, z)
        self.gfun = ca.Function("robust_g", [u, z], [g])
        self.jacfun = ca.Function("robust_jac", [u, z], [ca.jacobian(g, u)])
        lam = ca.SX.sym("lam", g.numel())
        self.hessfun = ca.Function(
            "robust_hess", [u, z, lam], [ca.hessian(f + ca.dot(lam, g), u)[0]]
        )
        self.lg = np.r_[self.lg, np.full(21, self.lo)]
        self.ug = np.r_[self.ug, np.full(21, self.hi)]
        self.original_lg = self.lg.copy()
        self.original_ug = self.ug.copy()
        strict = E.RUNCFG.get("solver_profile") == "strict"
        self.solver = ca.nlpsol(
            "robust",
            "ipopt",
            dict(x=u, p=z, f=f, g=g),
            {
                "ipopt.tol": 1e-9 if strict else 1e-5,
                "ipopt.constr_viol_tol": 1e-9 if strict else 1e-6,
                "ipopt.max_iter": 2000,
                "ipopt.nlp_scaling_method": "none" if strict else "gradient-based",
                "ipopt.acceptable_iter": 0,
                "ipopt.bound_relax_factor": 0.0,
                "ipopt.print_level": 0,
                "ipopt.sb": "yes",
                "print_time": False,
                "error_on_fail": False,
            },
        )

    def prepare(self, lower, upper, predecessor, nominal_predecessor):
        low, high = local_errors(self.v, lower, upper)
        self.lg = self.original_lg.copy()
        self.ug = self.original_ug.copy()
        self.lg[3:24] -= low[:, 1]
        self.ug[3:24] -= high[:, 1]
        self.lg[24:45] += (
            nominal_predecessor
            - predecessor.nominal_state[:, 0]
            - predecessor.lower_error[:, 0]
            + high[:, 0]
        )
        self.lg[45:66] -= low[:, 2]
        self.ug[45:66] -= high[:, 2]
        self.predecessor = predecessor
        self.local = (low, high)

    def bind(self, observer, network, epoch, now, public_leader):
        started = time.perf_counter_ns()
        packet = network.received(self.j, self.j + 1, now)
        d = vars(packet)
        if self.j:
            predecessor = remote(
                d,
                self.params.vehicle(self.j - 1),
                self.params.bounds(self.j - 1),
                epoch,
            )
        else:
            # Nominal-scenario Leader follows the public plan exactly.
            x = np.column_stack((public_leader[epoch : epoch + 21, :2], np.zeros(21)))
            predecessor = RobustPredictionTube(
                x,
                np.zeros_like(x),
                np.zeros_like(x),
                np.arange(epoch, epoch + 21),
                0,
                epoch - packet.prediction_base_step,
                "public_exact_nominal",
                True,
            )
        self.pending = (observer.lower.copy(), observer.upper.copy(), predecessor)
        self.tube_ms = (time.perf_counter_ns() - started) / 1e6

    def solve(self, x0, target, mission, own, nbs, warm):
        started = time.perf_counter_ns()
        i = self.senders.index(self.j)
        nominal = nbs[i][:, 0] + 20
        self.prepare(*self.pending, nominal)
        prepare_ms = (time.perf_counter_ns() - started) / 1e6 + getattr(
            self, "tube_ms", 0.0
        )
        u, x, r = super().solve(x0, target, mission, own, nbs, warm)
        lo, hi = self.local
        f = self.predecessor
        gap = f.nominal_state[:, 0] + f.lower_error[:, 0] - x[:, 0] - hi[:, 0]
        r.update(
            robust_min_gap=float(gap.min()),
            robust_gap_margin=float(gap.min() - 5),
            constraint_build_ms=prepare_ms,
        )
        self.diagnostics[-1]["robust"] = dict(
            nominal_state=x,
            self_lower=lo,
            self_upper=hi,
            absolute_epoch=f.absolute_epoch,
            predecessor_age=f.prediction_age,
            commitment_status=f.commitment_status,
            remote_nominal=f.nominal_state,
            remote_lower=f.lower_error,
            remote_upper=f.upper_error,
            nominal_gap=nominal - x[:, 0],
            robust_gap=gap,
            lb=self.lg,
            ub=[v if np.isfinite(v) else None for v in self.ug],
            min_inequality_margin=float(
                min(
                    np.min(
                        np.asarray(self.diagnostics[-1]["constraint_values"])[3:]
                        - self.lg[3:]
                    ),
                    np.min(
                        self.ug[3:]
                        - np.asarray(self.diagnostics[-1]["constraint_values"])[3:]
                    ),
                )
            ),
        )
        return u, x, r
