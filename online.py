"""Online centralized terminal reference selection; unchanged local robust MPC."""


import time
import numpy as np

from allocation import E, OPTIONS, equilibrium, reach_outer, Tightened, TRUST


class Coordinator:
    def compile(self, solvers):
        ca = E.ca
        u = ca.SX.sym("joint_input", 140)
        size = [6 + 42 * (2 + len(s.senders)) + len(s.senders) for s in solvers]
        packed = ca.SX.sym("joint_parameter", sum(size))
        cons = []
        objective = 0
        offset = 0
        previous = None
        for j, (s, n) in enumerate(zip(solvers, size)):
            uj = u[j * 20 : (j + 1) * 20]
            z = packed[offset : offset + n]
            offset += n
            g = s.gfun(uj, z)
            pos = g[0] + z[3]
            vel = g[1] + z[4]
            torque = g[2] + z[5]
            objective += g[0] ** 2 + g[1] ** 2
            cons.extend([g, torque - equilibrium(vel, s.v)])
            if j:
                cons.append(previous - pos)
            previous = pos
        self.solver = ca.nlpsol(
            "joint_terminal_online",
            "ipopt",
            dict(x=u, p=packed, f=objective, g=ca.vertcat(*cons)),
            OPTIONS,
        )

    def assign(
        self,
        observers,
        network,
        solvers,
        targets,
        missions,
        assumed,
        nbs,
        warm,
        epoch,
        now,
        leader,
        logger,
    ):
        started = time.perf_counter_ns()
        if not hasattr(self, "solver"):
            self.compile(solvers)
        packed, low, high, command_lo, command_hi, reach = [], [], [], [], [], []
        for j, s in enumerate(solvers):
            s.bind(observers[j], network, epoch, now, leader)
            i = s.senders.index(j)
            s.prepare(*s.pending, nbs[j][i][:, 0] + 20)
            x = observers[j].ekf.mean
            z = targets[j]
            packed.extend(
                np.r_[
                    x,
                    z,
                    missions[j].ravel(order="F"),
                    assumed[:, j, :2].ravel(order="F"),
                    *[a[:, :2].ravel(order="F") for a in nbs[j]],
                    np.zeros(len(s.senders)),
                ]
            )
            lo, hi = s.lg.copy(), s.ug.copy()
            r = reach_outer(x, s.v, (s.lo, s.hi))
            reach.append(r.tolist())
            lo[0] = max(r[0] - z[0], -TRUST)
            hi[0] = min(r[1] - z[0], TRUST)
            lo[1:3] = -np.inf
            hi[1:3] = np.inf
            low.extend(np.r_[lo, 0])
            high.extend(np.r_[hi, 0])
            if j:
                low.append(5 - solvers[j - 1].local[0][-1, 0] + s.local[1][-1, 0])
                high.append(np.inf)
            command_lo.extend(np.full(20, s.lo))
            command_hi.extend(np.full(20, s.hi))
        result = self.solver(
            x0=warm.T.ravel(),
            p=packed,
            lbx=command_lo,
            ubx=command_hi,
            lbg=low,
            ubg=high,
        )
        stats = self.solver.stats()
        u = np.array(result["x"]).reshape(7, 20)
        g = np.array(result["g"]).ravel()
        violation = float(
            max(
                0,
                np.max(np.array(low) - g),
                np.max(g - np.array(high)),
                np.max(np.array(command_lo) - u.ravel()),
                np.max(u.ravel() - np.array(command_hi)),
            )
        )
        accepted = bool(stats["success"] and np.isfinite(u).all() and violation <= 1e-9)
        trajectories = [
            E.predict_states(o.ekf.mean, cmd, s.v, 0.1)
            for o, cmd, s in zip(observers, u, solvers)
        ]
        terminal = np.array([a[-1] for a in trajectories])
        for j, s in enumerate(solvers):
            terminal[j, 2] = E.equilibrium_torque(terminal[j, 1], s.v)
            accepted &= bool(s.lo <= terminal[j, 2] <= s.hi)
        ref = np.array(targets)
        terminal_lower = np.array([s.local[0][-1, 0] for s in solvers])
        terminal_upper = np.array([s.local[1][-1, 0] for s in solvers])
        joint_gaps = (
            np.r_[leader[epoch + 20, 0], terminal[:-1, 0] + terminal_lower[:-1]]
            - terminal[:, 0]
            - terminal_upper
        )
        accepted &= bool(min(joint_gaps) >= 5 - 1e-9)
        logger.record(
            "joint_terminal_state",
            step=epoch,
            reference=ref,
            allocated=terminal,
            accepted=accepted,
            status=stats["return_status"],
            iterations=stats["iter_count"],
            violation=violation,
            wall_ms=(time.perf_counter_ns() - started) / 1e6,
            reach_outer=reach,
            joint_robust_gaps=joint_gaps,
            commands=u,
            terminal_lower=terminal_lower,
            terminal_upper=terminal_upper,
            terminal_variation=terminal - ref,
            active_constraints=np.flatnonzero(
                (abs(g - np.array(low)) <= 1e-6) | (abs(g - np.array(high)) <= 1e-6)
            ),
        )
        if not accepted:
            raise RuntimeError(
                "joint_terminal_state_rejected_" + stats["return_status"]
            )
        for t, value in zip(targets, terminal):
            t[:] = value
        return u


def verify_joint(predictions, solvers, leader, k):
    position = np.array([x[-1, 0] for x in predictions])
    under = np.array([s.local[0][-1, 0] for s in solvers])
    above = np.array([s.local[1][-1, 0] for s in solvers])
    if (
        np.min(np.r_[leader[k + 20, 0], position[:-1] + under[:-1]] - position - above)
        < 5 - 3e-9
    ):
        raise RuntimeError("independent_joint_terminal_spacing_rejected")
