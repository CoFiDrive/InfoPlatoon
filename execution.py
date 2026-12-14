"""Joint plan validation and command selection."""


from online import E, Tightened, Coordinator, verify_joint
from persistent_plan_manager import Manager, backup


class InjectedRejection(Exception):
    pass


class Execution:
    def __init__(self, mode, inj):
        self.mode = mode
        self.inj = inj
        self.manager = None
        self.coordinator = Coordinator()

    def step(
        self,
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
        params,
        logger,
        records,
        rawsol,
    ):
        if self.manager is None:
            self.manager = Manager(params, logger, self.mode)
        m = self.manager
        commands, predictions, diag = [], [], []
        reason = ""
        try:
            if self.inj and self.inj[0] <= k < self.inj[1]:
                raise InjectedRejection(f"injected_NLP_rejected_{self.inj[2]}")
            joint_warm = self.coordinator.assign(
                observers,
                network,
                solvers,
                targets,
                missions,
                assumed,
                nbs,
                warm,
                k,
                now,
                nominal,
                logger,
            )
            for j, s in enumerate(solvers):
                u, x, r = s.solve(
                    observers[j].ekf.mean.copy(),
                    targets[j],
                    missions[j],
                    assumed[:, j],
                    nbs[j],
                    joint_warm[j],
                )
                r.update(step=k, node=j + 1)
                d = s.diagnostics[-1]
                d.update(step=k, node=j + 1)
                records.append(r)
                rawsol.append(
                    dict(
                        step=k,
                        node=j + 1,
                        controls=u,
                        predicted_states=x,
                        target=targets[j],
                    )
                )
                if not r["success"]:
                    raise InjectedRejection(f"NLP_rejected_{j+1}")
                commands.append(u)
                predictions.append(x)
                diag.append(d)
            verify_joint(predictions, solvers, nominal, k)
            m.commit(k, commands, diag, nominal)
        except (InjectedRejection, ValueError) as e:
            reason = str(e)
        except RuntimeError as e:
            if not str(e).startswith(
                (
                    "joint_terminal_state_rejected_",
                    "independent_joint_terminal_spacing_rejected",
                )
            ):
                raise
            reason = str(e)
        if reason:
            logger.record("candidate_rejection", step=k, reason=reason)
        try:
            cmd = m.choose(k, observers, reason)
            if not reason:
                return cmd, commands, True
            return cmd, None, True
        except ValueError as e:
            logger.record("plan_refusal", step=k, reason=str(e), trigger=reason)
            if self.mode != "persistent":
                raise
            cmd = backup(k, observers, params, nominal, logger, str(e))
            # A backup action invalidates the previous open-loop command
            # induction. An old plan cannot be resumed after this action.
            if m.active:
                m.transition(m.active, "EXPIRED", k)
                m.active = None
            return cmd, None, False
