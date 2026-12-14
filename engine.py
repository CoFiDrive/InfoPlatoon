"""Distributed predictive control and simultaneous plant updates."""
import os, sys, json, time, traceback
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True
import numpy as np
import casadi as ca


from config.parameters import load_parameters

from models.vehicle_dynamics import (
    predict_states,
    discretize_dynamics,
    equilibrium_torque,
    symbolic_prediction,
)

from communication.configuration import load_network_config
from triggering.event_trigger import load_trigger_config
from communication.cached_prediction import align_prediction

from serialization import plain
from weights import select_weights
from channel import BenchmarkNetwork, configure

VARIANT = "normalized"
RUNCFG = {}
METHODS = ["PF", "PFL", "TPF", "TPLF"]
H = 20
STEPS = 79


def dump(p, x):
    p.write_text(json.dumps(plain(x), indent=2, allow_nan=False))


class Journal:
    def __init__(self, path):
        self.fp = path.open("x")
        self.n = 0
        self.now = 0.0

    def record(self, kind, **kw):
        if "event_id" in kw:
            kw["decision_event_id"] = kw.pop("event_id")
        self.n += 1
        r = dict(event_id=self.n, kind=kind, observed_virtual_time_s=self.now, **kw)
        self.fp.write(json.dumps(plain(r), allow_nan=False) + "\n")
        return r

    def close(self):
        self.fp.flush()
        self.fp.close()


class UniformSolver:
    def __init__(self, j, senders, p):
        self.j = j
        self.senders = senders
        v = p.vehicle(j)
        lo, hi = p.bounds(j)
        u = ca.SX.sym("u", H)
        x0 = ca.SX.sym("x0", 3)
        mission = ca.SX.sym("mission", H + 1, 2)
        own = ca.SX.sym("own", H + 1, 2)
        neighbors = [ca.SX.sym("nb" + str(s), H + 1, 2) for s in senders]
        target = ca.SX.sym("target", 3)
        x = symbolic_prediction(x0, u, v, 0.1, H)
        f = 0
        self.weight = RUNCFG["neighbor_weight"] / len(senders)
        edgeweights = ca.SX.sym("edgeweights", len(senders))
        self.history = {}
        self.current_reads = []
        sp = RUNCFG["position_scale_m"]
        sv = RUNCFG["speed_scale_m_s"]
        su = (hi - lo) / 2.0
        self.scales = [sp, sv, su]
        scaled = (
            lambda a, b: (a[0] - b[0]) ** 2 / sp**2 + (a[1] - b[1]) ** 2 / sv**2
        )
        parts = [0, 0, 0]
        edgecost = [0 for _ in senders]
        edgeunweighted = [0 for _ in senders]
        for k in range(H):
            z = x[k, :2]
            eq = (
                v.radius
                / v.efficiency
                * (v.drag * x[k, 1] ** 2 + v.mass * v.g * v.friction)
            )
            f += (
                10 * scaled(z, mission[k, :])
                + 10 * scaled(z, own[k, :])
                + (u[k] - eq) ** 2 / su**2
            )
            for edge, nb in enumerate(neighbors):
                unweighted = scaled(z, nb[k, :])
                f += edgeweights[edge] * unweighted
                edgecost[edge] += edgeweights[edge] * unweighted
                edgeunweighted[edge] += unweighted
            parts[0] += 10 * scaled(z, mission[k, :])
            parts[1] += 10 * scaled(z, own[k, :])
            parts[2] += (u[k] - eq) ** 2 / su**2
        gs = [(x[-1, :].T - target), x[:, 1]]
        lg = [0.0] * 3 + [0.0] * (H + 1)
        ug = [0.0] * 3 + [40.0] * (H + 1)
        adjacent = senders.index(
            j
        )  # sender j precedes follower j+1 in every original graph
        gs.append(neighbors[adjacent][:, 0] + 20 - x[:, 0])
        lg += [5.0] * (H + 1)
        ug += [ca.inf] * (H + 1)
        # Neighbor positions are shifted to the receiver's nominal coordinate. Undo20 for adjacent gap.
        packed = ca.vertcat(
            x0,
            target,
            ca.vec(mission),
            ca.vec(own),
            *[ca.vec(nb) for nb in neighbors],
            edgeweights,
        )
        self.fun = ca.Function("f", [u, packed], [f])
        self.gfun = ca.Function("g", [u, packed], [ca.vertcat(*gs)])
        self.lg = np.array(lg)
        self.ug = np.array(ug, dtype=float)
        self.lo = lo
        self.hi = hi
        self.solver = ca.nlpsol(
            "uniform",
            "ipopt",
            dict(x=u, p=packed, f=f, g=ca.vertcat(*gs)),
            {
                "ipopt.tol": 1e-9 if RUNCFG.get("solver_profile") == "strict" else 1e-5,
                "ipopt.constr_viol_tol": 1e-9
                if RUNCFG.get("solver_profile") == "strict"
                else 1e-6,
                "ipopt.max_iter": 2000,
                "ipopt.nlp_scaling_method": "none"
                if RUNCFG.get("solver_profile") == "strict"
                else "gradient-based",
                "ipopt.acceptable_iter": 0,
                "ipopt.bound_relax_factor": 0.0,
                "ipopt.print_level": 0,
                "ipopt.sb": "yes",
                "print_time": False,
                "error_on_fail": False,
            },
        )
        self.v = v
        components = ca.vertcat(*parts, sum(edgecost))
        self.partsfun = ca.Function("parts", [u, packed], [components])
        self.partgrads = ca.Function(
            "partgrad", [u, packed], [ca.jacobian(components, u).T]
        )
        self.edgefun = ca.Function("edges", [u, packed], [ca.vertcat(*edgecost)])
        self.edgeraw = ca.Function(
            "edgeraw", [u, packed], [ca.vertcat(*edgeunweighted)]
        )
        self.edgegrads = ca.Function(
            "edgegrad", [u, packed], [ca.jacobian(ca.vertcat(*edgecost), u).T]
        )
        self.gradfun = ca.Function("gradf", [u, packed], [ca.gradient(f, u)])
        self.jacfun = ca.Function(
            "jacg", [u, packed], [ca.jacobian(ca.vertcat(*gs), u)]
        )
        lam = ca.SX.sym("lambda", len(lg))
        self.hessfun = ca.Function(
            "lagrangian_hessian60",
            [u, packed, lam],
            [ca.hessian(f + ca.dot(lam, ca.vertcat(*gs)), u)[0]],
        )
        self.rawedgegrads = ca.Function(
            "rawedgegrad602",
            [u, packed],
            [ca.jacobian(ca.vertcat(*edgeunweighted), u).T],
        )
        self.diagnostics = []

    def solve(self, x0, target, mission, own, nbs, warm):
        basepack = np.r_[
            x0,
            target,
            mission.ravel(order="F"),
            own[:, :2].ravel(order="F"),
            *[a[:, :2].ravel(order="F") for a in nbs],
        ]
        gate_start = time.perf_counter_ns()
        weights, quality = select_weights(
            nbs, self.current_reads, self.history, RUNCFG, self.weight, self.scales
        )
        gate_ms = (time.perf_counter_ns() - gate_start) / 1e6
        packed = np.r_[basepack, weights]
        start = time.perf_counter_ns()
        res = self.solver(
            x0=warm, p=packed, lbx=self.lo, ubx=self.hi, lbg=self.lg, ubg=self.ug
        )
        solver_return_ns = time.perf_counter_ns()
        us = np.array(res["x"]).reshape(H)
        g = np.array(self.gfun(us, packed)).reshape(-1)
        status = self.solver.stats()
        vio = max(
            float(np.max(self.lg - g)),
            float(np.max(g - self.ug)),
            self.lo - float(min(us)),
            float(max(us)) - self.hi,
            0.0,
        )
        ok = bool(status["success"] and vio <= 1e-9 and np.isfinite(us).all())
        pred = predict_states(x0, us, self.v, 0.1)
        solve_wall_ms = (time.perf_counter_ns() - start) / 1e6
        lamg = np.array(res["lam_g"]).reshape(-1)
        lamx = np.array(res["lam_x"]).reshape(-1)
        jac = np.array(self.jacfun(us, packed))
        grad = np.array(self.gradfun(us, packed)).reshape(-1)
        parts = np.array(self.partsfun(us, packed)).reshape(-1)
        grads = np.array(self.partgrads(us, packed))
        edgegrad = np.array(self.edgegrads(us, packed))
        stationarity = grad + jac.T @ lamg + lamx
        equal = self.lg == self.ug
        near_lo = np.abs(g - self.lg) <= 1e-6
        near_hi = np.isfinite(self.ug) & (np.abs(g - self.ug) <= 1e-6)
        ixlo = np.abs(us - self.lo) <= 1e-6
        ixhi = np.abs(us - self.hi) <= 1e-6
        active = equal | near_lo | near_hi
        activejac = np.vstack([jac[active], np.eye(H)[ixlo | ixhi]])
        rownorm = np.linalg.norm(activejac, axis=1)
        activejac = activejac[rownorm > 1e-14] / rownorm[rownorm > 1e-14, None]
        _, singular, V = np.linalg.svd(activejac, full_matrices=True)
        rank = int(np.sum(singular > 1e-10 * singular[0])) if len(singular) else 0
        projector = np.eye(H) - V[:rank].T @ V[:rank]
        projected = projector @ grads
        comp = 0.0
        dual = 0.0
        for value, lbd, ubd, lm in list(zip(g, self.lg, self.ug, lamg)) + list(
            zip(us, np.full(H, self.lo), np.full(H, self.hi), lamx)
        ):
            if lbd == ubd:
                continue
            if np.isfinite(lbd):
                comp = max(comp, abs(max(-lm, 0) * (value - lbd)))
            else:
                dual = max(dual, max(-lm, 0))
            if np.isfinite(ubd):
                comp = max(comp, abs(max(lm, 0) * (ubd - value)))
            else:
                dual = max(dual, max(lm, 0))
        norms = np.linalg.norm(grads, axis=0)
        pnorms = np.linalg.norm(projected, axis=0)
        obj = float(res["f"])
        gn = np.linalg.norm(grad)
        hg = np.array(self.hessfun(us, packed, lamg))
        free = V[rank:].T
        reduced = free.T @ hg @ free
        mineig = float(np.min(np.linalg.eigvalsh(reduced))) if reduced.size else None
        rec = dict(
            case=RUNCFG["case"],
            position_scale_m=self.scales[0],
            speed_scale_m_s=self.scales[1],
            input_scale_Nm=self.scales[2],
            weight_policy=RUNCFG["weight_policy"],
            neighbor_weight=RUNCFG["neighbor_weight"],
            relative_stationarity_inf=float(np.max(abs(stationarity)))
            / max(
                1.0,
                float(np.max(abs(grad))),
                float(np.max(abs(jac.T @ lamg))),
                float(np.max(abs(lamx))),
            ),
            relative_complementarity=float(comp) / max(1.0, abs(obj)),
            success=ok,
            return_status=status["return_status"],
            iterations=int(status["iter_count"]),
            constraint_violation=vio,
            solve_wall_ms=solve_wall_ms,
            objective=obj,
            variant=VARIANT,
            in_degree=len(self.senders),
            edge_weight=self.weight,
            neighbors_in_objective=sum(w > 0 for w in weights),
            neighbors_in_safety_constraint=1,
            mission_cost=float(parts[0]),
            own_cost=float(parts[1]),
            input_cost=float(parts[2]),
            neighbor_cost=float(parts[3]),
            neighbor_cost_ratio=float(parts[3] / obj) if abs(obj) > 1e-15 else None,
            grad_mission_L2=float(norms[0]),
            grad_own_L2=float(norms[1]),
            grad_input_L2=float(norms[2]),
            grad_neighbor_L2=float(norms[3]),
            grad_total_L2=float(gn),
            grad_neighbor_over_total=float(norms[3] / gn) if gn > 1e-15 else None,
            projected_grad_mission_L2=float(pnorms[0]),
            projected_grad_own_L2=float(pnorms[1]),
            projected_grad_input_L2=float(pnorms[2]),
            projected_grad_neighbor_L2=float(pnorms[3]),
            stationarity_inf=float(np.max(abs(stationarity))),
            complementarity_inf=float(comp),
            dual_feasibility_inf=float(dual),
            KKT_unscaled_max=max(vio, float(np.max(abs(stationarity))), comp, dual),
            active_jacobian_rank=rank,
            active_inequality_count=int(np.sum(active & ~equal)),
            active_input_bounds=int(np.sum(ixlo | ixhi)),
            reduced_Lagrangian_min_eigenvalue=mineig,
            ipopt_reported_inf_du=float(status["iterations"]["inf_du"][-1]),
            ipopt_reported_inf_pr=float(status["iterations"]["inf_pr"][-1]),
        )
        rec.update(
            nlp_call_wall_ms=(solver_return_ns - start) / 1e6,
            controller=RUNCFG["controller"],
            policy=RUNCFG["policy"],
            effective_weights=weights,
            weight_sum=float(sum(weights)),
            gate_wall_ms=gate_ms,
        )
        diag = dict(
            quality=quality,
            packed=packed.tolist(),
            warm=np.asarray(warm).tolist(),
            controls=us.tolist(),
            lam_g=lamg.tolist(),
            lam_x=lamx.tolist(),
            grad_total=grad.tolist(),
            component_gradients=grads.tolist(),
            edge_gradients=edgegrad.tolist(),
            edge_costs=np.array(self.edgefun(us, packed)).reshape(-1).tolist(),
            edge_unweighted_costs=np.array(self.edgeraw(us, packed))
            .reshape(-1)
            .tolist(),
            constraint_values=g.tolist(),
            active_constraint_indices=np.flatnonzero(active).tolist(),
            active_input_indices=np.flatnonzero(ixlo | ixhi).tolist(),
            active_row_normalized_singular_values=singular.tolist(),
            diagnostic=rec.copy(),
        )
        self.diagnostics.append(diag)
        return us, pred, rec


class Input(np.ndarray):
    def __new__(cls, values, location):
        obj = np.asarray(values, dtype=float).view(cls)
        obj.location = location
        return obj


R = Path(__file__).resolve().parent


def run(method, folder, disturbance, executor):
    from prep import Scheduled as BenchmarkNetwork, Acceptance as UniformSolver
    from feedback import observer_bank, feedback, PROCESS

    folder.mkdir(exist_ok=False, parents=True)
    p = load_parameters()
    sc = RUNCFG["scenario"]
    nominal = np.array(sc["leader_profile"])
    state = np.array(sc["initial_state"])
    leader = nominal[0].copy()
    warm = np.tile(state[:, 2], (20, 1))
    assumed = np.stack(
        [predict_states(state[j], warm[:, j], p.vehicle(j), 0.1) for j in range(7)],
        axis=1,
    )
    observers = observer_bank(state, p)
    rng = np.random.default_rng(np.random.SeedSequence([sc["seed"], 602]))
    warm = np.stack([np.full(20, f.ekf.mean[2]) for f in observers], axis=1)
    assumed = np.stack(
        [
            predict_states(f.ekf.mean, warm[:, j], p.vehicle(j), 0.1)
            for j, f in enumerate(observers)
        ],
        axis=1,
    )
    jnl = Journal(folder / "events.jsonl")
    network = None
    cfg = configure(load_network_config(R / "config/constrained.json"), RUNCFG)
    network = BenchmarkNetwork(
        method, cfg, load_trigger_config(R / "config/ours.json"), p, jnl, RUNCFG
    )
    network.session = "offline61:" + method + ":" + folder.name
    network.control_active = False

    def advance(end):
        nonlocal now

        while now < end - 1e-12:
            now = round(min(end, now + 0.01), 12)
            jnl.now = now
            network.deliver(now)

    def emit(k, phase):
        jnl.now = now
        network.release_ns = round(now * 1e9)
        for s in network.triggers:
            if phase == "startup" and all(
                e in network.confirmed for e in network.edges if e[0] == s
            ):
                continue
            if s == 0:
                pred = np.column_stack(
                    [
                        leader[0] + np.arange(21) * 0.1 * leader[1],
                        np.full(21, leader[1]),
                        np.zeros(21),
                    ]
                )
                uu = np.zeros(20)
            else:
                pred = assumed[:, s - 1]
                uu = warm[:, s - 1]
            network.set_bound(
                s,
                np.zeros(3)
                if s == 0
                else np.maximum(
                    abs(observers[s - 1].lower), abs(observers[s - 1].upper)
                ),
            )
            network.set_local_inputs(
                s, np.zeros((3, 3)), np.zeros(3), np.zeros(2), None
            )
            network.emit(s, k, now, k, pred, uu, phase=phase)

    now = 0.0
    states = [state.copy()]
    leaders = [leader.copy()]
    controls = []
    records = []
    reads = []
    rawsol = []
    cycles = []
    failure = None
    failure_step = None
    startup = 0.0
    solvers = []
    step_start = None
    try:
        while not network.all_confirmed():
            emit(0, "startup")
            advance(round(now + 0.1, 12))
            if now > 10:
                raise RuntimeError("startup_timeout")
        while (
            network.queue or network.ack_queue or max(network.busy_until.values()) > now
        ):
            advance(round(now + 0.01, 12))
            if now > 10:
                raise RuntimeError("startup_drain_timeout")
        startup = now
        network.control_active = True
        network.last_poll = None
        solvers = [
            UniformSolver(j, [s for s, r in network.edges if r == j + 1], p)
            for j in range(7)
        ]

        for k in range(STEPS):
            step_start = time.perf_counter_ns()
            msg0 = network.message_construction_ns if network else 0
            emit0 = network.emit_ns if network else 0
            del0 = network.deliver_ns if network else 0
            advance(round(startup + k * 0.1, 12))
            candidates = []
            preds = []
            rr = []
            if network:
                network.deliver(now)
                emit(k, "control")
                network.deliver(now)
            comm_end = time.perf_counter_ns()
            nbs = []
            if network:
                for j, solver in enumerate(solvers):
                    aa = []
                    for s in solver.senders:
                        pkt = network.received(s, j + 1, now)
                        aligned = (
                            np.array(pkt.predicted_states, copy=True)
                            if RUNCFG["controller"] == "stale"
                            else align_prediction(
                                pkt, k, None if s == 0 else p.vehicle(s - 1), 0.1
                            )
                        )
                        aligned[:, 0] -= 20 * (j + 1 - s)
                        aa.append(aligned)
                        reads.append(
                            dict(
                                step=k,
                                sender=s,
                                receiver=j + 1,
                                sequence=pkt.sequence_id,
                                base=pkt.prediction_base_step,
                                generated_time=pkt.generated_time,
                                read_time=now,
                                cache_commit=network.cache_arrival[s, j + 1][1],
                                age_steps=k - pkt.prediction_base_step,
                                AoI_s=now - pkt.generated_time,
                                alignment="raw_unshifted"
                                if RUNCFG["controller"] == "stale"
                                else "Euler_shift_extend",
                                cache_update_count=sum(
                                    e["event"] == "cache_update"
                                    and e["sender"] == s
                                    and e["receiver"] == j + 1
                                    for e in network.events
                                ),
                            )
                        )
                    nbs.append(aa)
                    solver.current_reads = reads[-len(aa) :]
            control_start = time.perf_counter_ns()
            missions = []
            targets = []
            for j in range(7):
                mission = nominal[k : k + 21, :2].copy()
                mission[:, 0] -= 20 * (j + 1)
                missions.append(mission)
                targets.append(
                    np.r_[mission[-1], equilibrium_torque(mission[-1, 1], p.vehicle(j))]
                )
            for j, s in enumerate(solvers):
                s.bind(observers[j], network, k, now, nominal)
            applied, candidates, ack = executor.step(
                k,
                observers,
                network,
                solvers,
                targets,
                missions,
                assumed,
                nbs,
                warm,
                now,
                nominal,
                p,
                jnl,
                records,
                rawsol,
            )
            control_end = time.perf_counter_ns()
            new = np.stack(
                [
                    discretize_dynamics(state[j], applied[j], p.vehicle(j), 0.1)
                    for j in range(7)
                ]
            )
            w = float(disturbance[k])
            location = int(disturbance.location)
            if location > 0:
                new[location - 1, 1] += 0.1 * w
            new += rng.uniform(-PROCESS, PROCESS * 0.8, size=new.shape)
            delta = leader[:2] - nominal[k, :2]
            ln = nominal[k + 1].copy()
            ln[0] += delta[0] + 0.1 * delta[1]
            ln[1] += delta[1] + (0.1 * w if location == 0 else 0.0)
            gaps = np.r_[ln[0] - new[0, 0], new[:-1, 0] - new[1:, 0]]
            safe = bool(
                np.min(gaps) >= 5
                and np.all((new[:, 1] >= 0) & (new[:, 1] <= 40))
                and all(p.bounds(j)[0] <= new[j, 2] <= p.bounds(j)[1] for j in range(7))
            )
            state = new
            leader = ln
            states.append(state.copy())
            leaders.append(leader.copy())
            controls.append(applied)
            records.extend(rr)
            jnl.record(
                "offline_state_step",
                step=k,
                actual_input=applied,
                state=state,
                leader=leader,
                disturbance=w,
                safety_PASS=safe,
            )
            if not safe:
                raise RuntimeError("actual_sample_constraint_failure")
            feedback_start = time.perf_counter_ns()
            feedback(observers, state, applied, rng, jnl, k + 1)
            jnl.record(
                "ekf_timing",
                step=k,
                wall_ms=(time.perf_counter_ns() - feedback_start) / 1e6,
            )
            if ack:
                executor.manager.acknowledge(k, applied)
            if candidates is None:
                candidates = [np.full(20, u) for u in applied]
            for j, us in enumerate(candidates):
                warm[:-1, j] = us[1:]
                shift = predict_states(observers[j].ekf.mean, us[1:], p.vehicle(j), 0.1)
                warm[-1, j] = equilibrium_torque(shift[-1, 1], p.vehicle(j))
                assumed[:-1, j] = shift
                assumed[-1, j] = discretize_dynamics(
                    shift[-1], warm[-1, j], p.vehicle(j), 0.1
                )
            end = time.perf_counter_ns()
            cycles.append(
                dict(
                    step=k,
                    completed=True,
                    full_offline_step_ms=(end - step_start) / 1e6,
                    communication_preparation_ms=(comm_end - step_start) / 1e6,
                    cache_read_ms=(control_start - comm_end) / 1e6,
                    local_control_ms=(control_end - control_start) / 1e6,
                    nlp_call_ms=sum(r["nlp_call_wall_ms"] for r in rr),
                    message_construction_ms=(network.message_construction_ns - msg0)
                    / 1e6
                    if network
                    else 0.0,
                    emit_inclusive_ms=(network.emit_ns - emit0) / 1e6
                    if network
                    else 0.0,
                    deliver_inclusive_ms=(network.deliver_ns - del0) / 1e6
                    if network
                    else 0.0,
                    real_communication_sleep_ms=0.0,
                    model_feedback_ms=(end - control_end) / 1e6,
                )
            )
            step_start = None
    except Exception:
        failure = traceback.format_exc()
        failure_step = k if "k" in locals() else None
        if step_start is not None:
            cycles.append(
                dict(
                    step=failure_step,
                    completed=False,
                    full_offline_step_ms=(time.perf_counter_ns() - step_start) / 1e6,
                )
            )
        jnl.record("offline_failure", applied_steps=len(controls), error=failure)
    finally:
        dump(
            folder / "nlp_diagnostics.json",
            [d for ss in solvers for d in ss.diagnostics],
        )
        dump(folder / "failure.json", failure)
        dump(folder / "solver_records.json", records)
        dump(folder / "raw_solutions.json", rawsol)
        dump(folder / "cache_reads.json", reads)
        dump(folder / "cycles.json", cycles)
        dump(
            folder / "network_contract.json", network.contract_events if network else []
        )
        dump(
            folder / "packets.json",
            [vars(pkt) for pkt in network.packets] if network else [],
        )
        dump(
            folder / "settings.json",
            dict(
                method=method,
                scenario=RUNCFG,
                input_scale_per_vehicle=[
                    (p.bounds(j)[1] - p.bounds(j)[0]) / 2 for j in range(7)
                ],
                edges=network.edges if network else [],
            ),
        )
        np.savez_compressed(
            folder / "trajectory.npz",
            states=np.array(states),
            leader=np.array(leaders),
            controls=np.array(controls).reshape(-1, 7),
            disturbance=np.asarray(disturbance),
            location=int(disturbance.location),
            nominal_leader=nominal,
        )
        jnl.close()
    result = dict(
        method=method,
        controller=RUNCFG["controller"],
        completed=len(controls) == STEPS and failure is None,
        applied_steps=len(controls),
        failure=failure,
        failure_step=failure_step,
        startup_virtual_s=startup,
        solver_calls=len(records),
        new_formal_runs=0,
        execution_mode="offline numerical solver, synchronous files, virtual network time, no actuator or Owner",
    )
    dump(folder / "result.json", result)
    return result
