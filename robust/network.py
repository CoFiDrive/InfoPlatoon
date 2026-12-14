"""bounded-estimate metadata travels WITH the actual message, including delay/loss."""
from dataclasses import dataclass, field, replace
import heapq
import numpy as np
from communication.v2v import Packet
from communication.event_network import EventNetwork


@dataclass(frozen=True)
class BoundedPacket(Packet):
    estimation_bound: np.ndarray = field(default_factory=lambda: np.zeros(3))


class BoundedEventNetwork(EventNetwork):
    def __init__(self, method, network_config, trigger_config, params):
        # The same extra 24 bytes for every mode, including nominal ablation.
        transported = replace(
            network_config,
            senders={
                s: replace(c, extra_payload_bytes=c.extra_payload_bytes + 24)
                for s, c in network_config.senders.items()
            },
        )
        super().__init__(method, transported, trigger_config, params)
        self.transported_config = transported
        self.bound_to_send = {}

    def set_bound(self, sender, bound):
        b = np.asarray(bound, float).reshape(3).copy()
        if not np.isfinite(b).all() or (b < 0).any():
            raise ValueError("Invalid message estimation bound")
        b.setflags(write=False)
        self.bound_to_send[sender] = b

    def emit(
        self, sender, step, time, base, states, controls, phase="control", attempt=0
    ):
        emitted = super().emit(
            sender, step, time, base, states, controls, phase, attempt
        )
        if not emitted:
            return emitted
        if sender not in self.bound_to_send:
            raise RuntimeError("No local estimation bound for message")
        replacements = {
            id(p): BoundedPacket(
                **p.__dict__, estimation_bound=self.bound_to_send[sender]
            )
            for p in emitted
        }
        # Replace only this emit's generated packets before any delivery, preserving queue scheduling.
        self.packets = [replacements.get(id(p), p) for p in self.packets]
        self.queue = [
            (t, ticket, replacements.get(id(p), p)) for t, ticket, p in self.queue
        ]
        heapq.heapify(self.queue)
        emitted = [replacements[id(p)] for p in emitted]
        self.triggers[sender].last_packet = emitted[0]
        return emitted
