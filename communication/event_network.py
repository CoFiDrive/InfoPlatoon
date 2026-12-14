"""Network subclass gates periodic emission using sender-local decisions only."""
from communication.v2v import Network
from triggering.event_trigger import LocalTrigger


class EventNetwork(Network):
    def __init__(self, method, network_config, trigger_config, params):
        super().__init__(method, network_config.senders, network_config.seed)
        active = {s for s, r in self.edges}
        self.triggers = {
            s: LocalTrigger(
                s,
                trigger_config,
                None if s == 0 else params.vehicle(s - 1),
                params.dt,
                self.configs[s].effective_period,
            )
            for s in active
        }
        self.local_inputs = {}
        self.decisions = []

    def set_local_inputs(
        self, sender, covariance, bound, innovation, estimated_gap=None
    ):
        # Values obtained only from this sender's filter and own received predecessor cache.
        self.local_inputs[sender] = (covariance, bound, innovation, estimated_gap)

    def emit(
        self, sender, step, time, base, states, controls, phase="control", attempt=0
    ):
        if sender not in self.triggers:
            return []
        trigger = self.triggers[sender]
        if phase == "startup":
            emitted = super().emit(
                sender, step, time, base, states, controls, phase, attempt
            )
            if emitted:
                trigger.sent(emitted[0], step, time)
            return emitted
        P, b, innovation, gap = self.local_inputs.get(sender, (None, None, None, None))
        record = trigger.decide(step, time, states, P, b, innovation, gap)
        emitted = []
        if record["decision"]:
            emitted = super().emit(
                sender, step, time, base, states, controls, phase, attempt
            )
            if not emitted:
                raise RuntimeError("Trigger rate accounting disagrees with network")
            trigger.sent(emitted[0], step, time)
        record["sent_packets"] = len(emitted)
        record["offered_bytes"] = sum(p.payload_bytes for p in emitted)
        record["inter_event_time_s"] = (
            record["time_since_last_attempt_s"] if emitted else None
        )
        self.decisions.append(record)
        return emitted
