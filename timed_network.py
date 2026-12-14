import heapq, json, time

from communication.v2v import Network
from robust.network import BoundedEventNetwork, BoundedPacket
from serialization import plain


class Journal:
    def __init__(self, path):
        self.fp = path.open("x")
        self.rows = []

    def record(self, kind, **kw):
        if "event_id" in kw:
            kw["decision_event_id"] = kw.pop("event_id")
        r = dict(
            event_id=len(self.rows) + 1,
            kind=kind,
            observed_monotonic_ns=time.perf_counter_ns(),
            **kw,
        )
        self.rows.append(r)
        self.fp.write(json.dumps(plain(r), allow_nan=False) + "\n")
        self.fp.flush()
        return r

    def close(self):
        self.fp.close()


class TimedNetwork(BoundedEventNetwork):
    def __init__(self, method, cfg, trigger, params, journal):
        super().__init__(method, cfg, trigger, params)
        self.journal = journal
        self.audit = []
        self.release_ns = None
        self.session = None

    def log(self, event, now, packet, **kw):
        super().log(event, now, packet, **kw)
        self.journal.record(
            "network_" + event,
            session=self.session,
            message_id=f"{self.session}:{packet.sender_id}:{packet.receiver_id}:{packet.sequence_id}",
            model_step=packet.generated_step,
            model_time_s=packet.generated_step * 0.1,
            release_monotonic_ns=self.release_ns,
            actual_send_monotonic_ns=round(packet.generated_time * 1e9),
            arrival_time_s=kw.get("arrival_time"),
            network_event=self.events[-1],
        )

    def emit(
        self, sender, step, now, base, states, controls, phase="control", attempt=0
    ):
        if sender not in self.triggers:
            return []
        t = self.triggers[sender]
        P, b, innovation, gap = self.local_inputs.get(sender, (None, None, None, None))
        raw = (
            t.decide(step, now, states, P, b, innovation, gap)
            if phase != "startup"
            else dict(decision=True, reason="startup_retry")
        )
        model_ok = (
            phase == "startup"
            or t.last_step is None
            or step - t.last_step >= t.minimum_steps
        )
        wall_ok = self.due(sender, now)
        decision = bool(raw["decision"] and model_ok and wall_ok)
        row = dict(
            session=self.session,
            sender=sender,
            model_step=step,
            model_time_s=step * 0.1,
            release_monotonic_ns=self.release_ns,
            decision_monotonic_ns=round(now * 1e9),
            phase=phase,
            attempt=attempt,
            raw_trigger=raw,
            raw_trigger_decision=bool(raw["decision"]),
            model_interval_ok=model_ok,
            real_rate_ok=wall_ok,
            decision=decision,
            deferred=bool(raw["decision"] and not decision),
            network_sent=False,
            sequences=[],
            message_ids=[],
        )
        # Persist the attempted decision before transmission, including exceptions.
        event = self.journal.record("send_decision", **row)
        row["event_id"] = event["event_id"]
        emitted = []
        if decision:
            if sender not in self.bound_to_send:
                raise ValueError("bound_missing_before_send")
            emitted = Network.emit(
                self, sender, step, now, base, states, controls, phase, attempt
            )
            if not emitted:
                raise RuntimeError("atomic_rate_gate_disagreed")
            replacements = {
                id(p): BoundedPacket(
                    **vars(p), estimation_bound=self.bound_to_send[sender]
                )
                for p in emitted
            }
            self.packets[-len(emitted) :] = [replacements[id(p)] for p in emitted]
            self.queue = [
                (tm, ticket, replacements.get(id(p), p)) for tm, ticket, p in self.queue
            ]
            heapq.heapify(self.queue)
            emitted = [replacements[id(p)] for p in emitted]
            t.sent(emitted[0], step, now)
        row.update(
            network_sent=bool(emitted),
            sequences=[p.sequence_id for p in emitted],
            message_ids=[
                f"{self.session}:{p.sender_id}:{p.receiver_id}:{p.sequence_id}"
                for p in emitted
            ],
            sent_packets=len(emitted),
            actual_send_monotonic_ns=round(now * 1e9) if emitted else None,
        )
        self.audit.append(row)
        self.decisions.append(
            dict(
                raw,
                decision=decision,
                sender=sender,
                step=step,
                time_s=now,
                sent_packets=len(emitted),
                event_id=row["event_id"],
            )
        )
        self.journal.record("send_result", **row)
        return emitted
