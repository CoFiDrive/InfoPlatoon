"""Run a platoon simulation with certified plan recovery."""
import argparse

import json
from pathlib import Path
import sys
import time

import numpy as np

import prep
from admission import bind, verify
from certificate import box_member, individual, joint
from persistent_plan_manager import Manager

execution = prep.execution


class CertifiedManager(Manager):
    def commit(self, k, commands, diag, leader):
        start = time.perf_counter_ns()
        terminal = np.array([d["packed"][3:6] for d in diag])
        local = all(d["diagnostic"]["success"] for d in diag)
        certificates = [individual(j, float(t[1]))[:2] for j, t in enumerate(terminal)]
        sets = [
            c if t[1] not in (0.0, 0.1) else None
            for t, (c, _) in zip(terminal, certificates)
        ]
        entry = []
        for c, target, d in zip(sets, terminal, diag):
            r = d["robust"]
            entry.append(
                bool(
                    c is not None
                    and abs(c["ref"][2] - target[2]) <= 1e-9
                    and box_member(
                        c,
                        r["nominal_state"][-1],
                        r["self_lower"][-1],
                        r["self_upper"][-1],
                        target,
                    )
                )
            )
        cert_end = time.perf_counter_ns()
        gaps = joint(sets, terminal, leader[k + 20 : k + 31, 0])
        common = bool(gaps is not None and gaps.min() >= 5.0)
        accepted = local and common and all(entry)
        self.log.record(
            "terminal_gate",
            step=k,
            accepted=accepted,
            entry=entry,
            terminal=terminal,
            individual_reasons=[reason for _, reason in certificates],
            joint_pass=common,
            min_terminal_gap=float(gaps.min()) if gaps is not None else None,
            certificate_ms=(cert_end - start) / 1e6,
            verification_ms=(time.perf_counter_ns() - cert_end) / 1e6,
        )
        if not accepted:
            raise ValueError("blocking_terminal_certificate_rejected")
        self.pending = (
            terminal,
            dict(
                conditional_certificate=accepted,
                all_local_nlp=local,
                joint_pass=common,
                terminal_entry_pass=all(entry),
            ),
        )
        self.leader = leader
        try:
            super().commit(k, commands, diag, leader)
        finally:
            self.pending = None

    def transition(self, plan, phase, k):
        if phase == "PROPOSED":
            terminal, evidence = self.pending
            if not plan.terms or not all(
                np.allclose(t.reference, target, rtol=0, atol=1e-9)
                for t, target in zip(plan.terms, terminal)
            ):
                raise ValueError("terminal_reference_binding_failed")
            payload = dict(
                id=plan.id,
                version=plan.version,
                start=plan.start,
                expiration=plan.expiration,
                terminal=terminal.tolist(),
            )
            plan.binding = bind(payload, evidence)
            verify(plan.binding, payload, evidence, k, self.version)
        super().transition(plan, phase, k)

    def choose(self, k, observers, reason):
        p = self.active
        if p is not None:
            b = p.binding
            if (p.id, p.version, p.start, p.expiration) != (
                b.plan_id,
                b.version,
                b.start,
                b.expiration,
            ) or p.version != self.version:
                raise ValueError("active_certificate_version_mismatch")
            if k >= p.terminal_epoch:
                start = time.perf_counter_ns()
                x = np.array([o.ekf.mean for o in observers])
                lower = np.array([o.lower for o in observers])
                upper = np.array([o.upper for o in observers])
                phase = k - p.terminal_epoch
                ok = (
                    p.start <= k < p.expiration
                    and k == p.next_epoch
                    and len(p.terms) == 7
                    and all(
                        term.contains(x[j], lower[j], upper[j], phase)
                        for j, term in enumerate(p.terms)
                    )
                )
                why = "" if ok else "epoch_or_posterior_or_membership"
                if ok:
                    positions = np.array(
                        [
                            [t.reference_at(h)[0] for t in p.terms]
                            for h in (phase, phase + 1)
                        ]
                    )
                    support = np.array([t.extents[0] for t in p.terms])
                    gaps = np.column_stack(
                        (self.leader[k : k + 2, 0], positions[:, :-1] - support[:-1])
                    )
                    ok = bool(np.min(gaps - positions - support) >= 5.0)
                    if not ok:
                        why = "joint_successor_spacing"
                if ok:
                    for j, term in enumerate(p.terms):
                        lo, hi = self.params.bounds(j)
                        command = term.command(x[j], k - p.terminal_epoch)
                        if (
                            term.vehicle != self.params.vehicle(j)
                            or term.invariant_slack <= 0
                            or not lo <= command <= hi
                            or not observers[j].ready
                        ):
                            ok, why = False, "parameter_input_or_observer"
                if not self.allow_lqr:
                    ok, why = False, "lqr_disabled_comparison"
                self.log.record(
                    "runtime_lqr_gate",
                    step=k,
                    accepted=ok,
                    reason=why,
                    plan_id=p.id,
                    version=p.version,
                    wall_ms=(time.perf_counter_ns() - start) / 1e6,
                )
                if not ok:
                    raise ValueError(why)
        return super().choose(k, observers, reason)


B_PROFILES = {
    "B1": (),
    "B2": ((6, 34, 0.45),),
    "B3": ((6, 29, -0.45), (34, 66, 0.4)),
    "B4": ((4, 21, 0.55), (24, 41, -0.3), (45, 69, 0.2)),
    "B5": ((3, 18, 0.35), (18, 35, 0.55), (40, 59, -0.4), (60, 77, -0.25)),
}


def schedule(condition, seed, steps):
    loss = 0.3 if condition.startswith("A") or condition in ("C2", "C3") else 0.0
    windows = [(None, "both", 2.0, 2.5)] if loss else []
    count = {"A1": 1, "A2": 2, "A3": 3, "A4": 3}.get(condition, 0)
    rng = np.random.default_rng([seed, 607])
    epoch = int(rng.integers(20, 23))
    vehicle = int(rng.integers(1, 8))
    injections = dict.fromkeys(range(epoch, epoch + count), vehicle)
    if condition == "A4":
        windows.extend([(None, "both", 4.5, 5.0), (None, "both", 6.5, 7.0)])
        injections.update(dict.fromkeys(range(45, 48), 1 + vehicle % 7))
    if condition == "C3":
        # Let the currently committed plan approach its terminal epoch.
        for epoch in (85, steps // 2):
            windows.extend([(None, "both", epoch * 0.1, epoch * 0.1 + 0.5)])
            injections.update(dict.fromkeys(range(epoch, epoch + 22), vehicle))
    return loss, windows, injections


def run(condition, seed, topology, weights, out):
    steps = 79
    arm = "integrated"
    source = Path(__file__).parent / "config/scenario.json"
    scenario = json.loads(source.read_text())
    scenario.update(
        controller=weights,
        policy=weights,
        case=f"{topology}_{condition}_{seed}_{weights}",
    )

    loss, windows, injections = schedule(
        "A0" if condition == "B4_A0" else condition, seed, steps
    )
    # Use the archived scenario's physical initial state and a new per-seed
    # channel/plant realization. Dynamic profiles preserve its initial speed.
    speed = scenario.pop("speed")
    segments = B_PROFILES.get("B4" if condition == "B4_A0" else condition, ())
    if condition.startswith("C"):
        segments = ((10, 65, 0.15), (steps // 2 + 24, steps // 2 + 70, -0.15))
    reference = prep.profile(1221 - 21, speed, segments)
    prep.preview(reference, steps - 1)
    scenario["scenario"] = dict(
        scenario["scenario"], seed=seed, leader_profile=reference.tolist()
    )
    scenario.update(
        iid_loss=loss,
        outage_duration=0.0,
        steps=steps,
        final_design=dict(
            condition=condition, windows=windows, injections=injections, arm=arm
        ),
    )
    execution.E.RUNCFG = scenario
    execution.E.VARIANT = scenario["case"]

    prep.Scheduled.windows = tuple(windows)
    prep.Acceptance.injections = injections
    CertifiedManager.allow_lqr = True
    execution.Manager = CertifiedManager
    executor = execution.Execution("persistent", None)
    return execution.E.run(
        topology, out, execution.E.Input(np.zeros(steps), 0), executor
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--topology", choices=["TPF", "PF", "PFL", "TPLF"], default="TPF"
    )
    parser.add_argument("--condition", choices=["B4_A0", "B4", "A0"], default="B4_A0")
    parser.add_argument(
        "--weights", choices=["fixed", "precision"], default="precision"
    )
    parser.add_argument("--seed", type=int, default=50117)
    parser.add_argument("--out", type=Path, required=True)
    result = run(**vars(parser.parse_args()))
    print(json.dumps(result))
    sys.exit(0 if result["completed"] else 1)
