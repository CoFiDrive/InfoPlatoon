"""In-process joint commitment. No vehicle may install an individual candidate."""
from dataclasses import dataclass
import hashlib
import time
import numpy as np
from terminal import (
    design,
    joint_lower,
    PROCESS,
    DT,
    equilibrium_torque,
    discretize_dynamics,
)


@dataclass
class Plan:
    id: str
    version: int
    start: int
    expiration: int
    terminal_epoch: int
    commands: np.ndarray
    nominal: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    robust_gap: np.ndarray
    terms: tuple
    terminal_gaps: np.ndarray
    neighbors: tuple
    phase: str = "PROPOSED"
    next_epoch: int = 0


def future_gaps(x, lo, hi, leader):
    lower = x[:, :, 0] + lo[:, :, 0]
    upper = x[:, :, 0] + hi[:, :, 0]
    return np.column_stack((leader, lower[:, :-1])) - upper


class Manager:
    def __init__(self, params, logger, mode):
        self.params = params
        self.log = logger
        self.mode = mode
        self.active = None
        self.version = 0
        self.awaiting = None

    def transition(self, plan, phase, k):
        plan.phase = phase
        self.log.record(
            "plan_transition",
            step=k,
            plan_id=plan.id,
            version=plan.version,
            state=phase,
            start=plan.start,
            expiration=plan.expiration,
        )

    def commit(self, k, commands, diag, leader):
        began = time.perf_counter_ns()
        x = np.stack([d["robust"]["nominal_state"] for d in diag], axis=1)
        lo = np.stack([d["robust"]["self_lower"] for d in diag], axis=1)
        hi = np.stack([d["robust"]["self_upper"] for d in diag], axis=1)
        assert all(
            np.array_equal(d["robust"]["absolute_epoch"], np.arange(k, k + 21))
            for d in diag
        )
        commands = np.array(commands).T
        bounds = np.array([self.params.bounds(j) for j in range(7)])
        lg = future_gaps(x, lo, hi, leader[k : k + 21, 0])
        if (
            np.min(lg) < 5 - 1e-9
            or np.any(x[:, :, 1] + lo[:, :, 1] < -1e-9)
            or np.any(x[:, :, 1] + hi[:, :, 1] > 40 + 1e-9)
            or np.any(x[:, :, 2] + lo[:, :, 2] < bounds[:, 0] - 1e-9)
            or np.any(x[:, :, 2] + hi[:, :, 2] > bounds[:, 1] + 1e-9)
            or np.any(commands < bounds[:, 0] - 1e-9)
            or np.any(commands > bounds[:, 1] + 1e-9)
        ):
            raise ValueError("joint_open_loop_certificate_rejected")
        t0 = time.perf_counter_ns()
        terminal_epoch = k + 20
        terminal_end = min(terminal_epoch + 10, len(leader) - 1)
        terms = ()
        tgap = np.empty((0, 7))
        terminal_reason = ""
        if self.mode != "open":
            try:
                terms = tuple(
                    design(self.params.vehicle(j), self.params.bounds(j), *x[-1, j, :2])
                    for j in range(7)
                )
                tgap = joint_lower(terms, leader[terminal_epoch : terminal_end + 1, 0])
                if np.min(tgap) < 5:
                    terminal_reason = "joint_terminal_spacing"
                    terms = ()
            except (ValueError, np.linalg.LinAlgError) as e:
                terminal_reason = str(e)
                terms = ()
        expiry = terminal_end if terms else terminal_epoch
        ident = hashlib.sha256(
            commands.tobytes()
            + x.tobytes()
            + lo.tobytes()
            + hi.tobytes()
            + str((k, self.version + 1)).encode()
        ).hexdigest()
        neighbors = tuple(
            tuple((q["sender"], q["sequence"], q["base"]) for q in d["quality"])
            for d in diag
        )
        plan = Plan(
            ident,
            self.version + 1,
            k,
            expiry,
            terminal_epoch,
            commands,
            x,
            lo,
            hi,
            lg,
            terms,
            tgap,
            neighbors,
            next_epoch=k,
        )
        self.transition(plan, "PROPOSED", k)
        for j, d in enumerate(diag):
            if not d["diagnostic"]["success"]:
                raise ValueError("local_ack_denied")
            self.log.record("plan_local_ack", step=k, plan_id=ident, vehicle=j + 1)
        self.transition(plan, "ACKNOWLEDGED", k)
        self.transition(plan, "COMMITTED", k)
        if self.active is not None:
            self.transition(self.active, "EXPIRED", k)
        self.active = plan
        self.version = plan.version
        self.transition(plan, "ACTIVE", k)
        self.log.record(
            "plan_certificate",
            step=k,
            plan_id=ident,
            terminal_reason=terminal_reason,
            min_robust_gap=float(lg.min()),
            wall_ms=(time.perf_counter_ns() - began) / 1e6,
            terminal_design_ms=(time.perf_counter_ns() - t0) / 1e6,
            commands=commands,
            nominal=x,
            lower=lo,
            upper=hi,
            terminal_robust_gaps=tgap,
            terminal_sets=[
                dict(
                    reference=t.reference,
                    K=t.K,
                    P=t.P,
                    W=t.W,
                    radius=t.radius,
                    extents=t.extents,
                    invariant_slack=t.invariant_slack,
                )
                for t in terms
            ],
            neighbor_inputs=neighbors,
            commitment="all_7_local_simulator_acknowledgements",
        )

    def choose(self, k, observers, reason):
        start = time.perf_counter_ns()
        plan = self.active
        if plan is None or k != plan.next_epoch or k >= plan.expiration:
            raise ValueError("plan_missing_out_of_sequence_or_expired")
        estimates = np.array([o.ekf.mean for o in observers])
        lower = np.array([o.lower for o in observers])
        upper = np.array([o.upper for o in observers])
        i = k - plan.start
        operation = "new" if not reason else "retained"
        membership_started = time.perf_counter_ns()
        if k < plan.terminal_epoch:
            if reason and self.mode != "persistent":
                raise ValueError("open_loop_retention_disabled")
            # Independent enclosures are both sound when the preceding command
            # was applied and acknowledged. Their intersection must be nonempty.
            lo = np.maximum(estimates + lower, plan.nominal[i] + plan.lower[i])
            hi = np.minimum(estimates + upper, plan.nominal[i] + plan.upper[i])
            if np.any(lo > hi + 1e-9):
                raise ValueError("retained_tube_observation_inconsistent")
            cmd = plan.commands[i].copy()
            gap = float(plan.robust_gap[i : i + 2].min())
            membership_ms = (time.perf_counter_ns() - membership_started) / 1e6
            lqr_ms = 0.0
        else:
            if not plan.terms or not all(
                t.contains(estimates[j], lower[j], upper[j], k - plan.terminal_epoch)
                for j, t in enumerate(plan.terms)
            ):
                raise ValueError("terminal_membership_not_established")
            membership_ms = (time.perf_counter_ns() - membership_started) / 1e6
            start_lqr = time.perf_counter_ns()
            cmd = np.array(
                [
                    t.command(estimates[j], k - plan.terminal_epoch)
                    for j, t in enumerate(plan.terms)
                ]
            )
            lqr_ms = (time.perf_counter_ns() - start_lqr) / 1e6
            gap = float(
                plan.terminal_gaps[
                    k - plan.terminal_epoch : k - plan.terminal_epoch + 2
                ].min()
            )
            operation = "terminal_lqr"
        self.awaiting = (k, cmd.copy())
        self.log.record(
            "plan_command",
            step=k,
            plan_id=plan.id,
            operation=operation,
            rejection=reason,
            robust_gap=gap,
            command=cmd,
            wall_ms=(time.perf_counter_ns() - start) / 1e6,
            membership_ms=membership_ms,
            lqr_ms=lqr_ms,
        )
        return cmd

    def acknowledge(self, k, applied):
        if (
            self.awaiting is None
            or k != self.awaiting[0]
            or not np.array_equal(applied, self.awaiting[1])
        ):
            raise ValueError("applied_command_mismatch")
        self.active.next_epoch = k + 1
        self.awaiting = None


def backup(k, observers, params, leader, logger, reason):
    """Independent one-step equilibrium command with interval gate.

    A refusal stops application. A successful step provides no guarantee
    that another backup input will be admissible at the next epoch.
    """
    x = np.array([o.ekf.mean for o in observers])
    low = np.array([o.lower for o in observers])
    high = np.array([o.upper for o in observers])
    nxt = []
    low1 = []
    high1 = []
    commands = []
    for j, o in enumerate(observers):
        v = params.vehicle(j)
        a, b = params.bounds(j)
        if not o.ready:
            raise ValueError("backup_observer_not_ready")
        cmd = equilibrium_torque(x[j, 1], v)
        if not a <= cmd <= b:
            raise ValueError("backup_command_refused")
        bounds = np.array([x[j] + low[j], x[j] + high[j]])
        if (
            bounds[0, 1] < 0
            or bounds[1, 1] > 40
            or bounds[0, 2] < a
            or bounds[1, 2] > b
            or 1 - DT / v.tau < 0
            or 1 - 2 * DT * v.drag / v.mass * 40 < 0
        ):
            raise ValueError("backup_domain_refused")
        z = discretize_dynamics(x[j], cmd, v, DT)
        l = discretize_dynamics(bounds[0], cmd, v, DT) - PROCESS
        h = discretize_dynamics(bounds[1], cmd, v, DT) + PROCESS * 0.8
        if l[1] < 0 or h[1] > 40 or l[2] < a or h[2] > b:
            raise ValueError("backup_successor_domain_refused")
        nxt.append(z)
        low1.append(l - z)
        high1.append(h - z)
        commands.append(cmd)
    gap = future_gaps(
        np.array([x, nxt]),
        np.array([low, low1]),
        np.array([high, high1]),
        leader[k : k + 2, 0],
    )
    if gap.min() < 5:
        raise ValueError("backup_spacing_refused")
    logger.record(
        "backup_command",
        step=k,
        rejection=reason,
        command=commands,
        robust_gap=float(gap.min()),
    )
    return np.array(commands)
