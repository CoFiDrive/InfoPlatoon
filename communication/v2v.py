"""discrete-event unicast network. No controller can read a queued packet."""
from dataclasses import dataclass
import heapq
import math
import numpy as np


def topology_edges(method, count=7):
    if method not in ("PF", "PFL", "TPF", "TPLF"):
        raise ValueError("Unknown topology")
    edges = []
    for receiver in range(1, count + 1):
        senders = {receiver - 1}
        if method in ("PFL", "TPLF") or (method == "TPF" and receiver == 2):
            senders.add(0)
        if method in ("TPF", "TPLF") and receiver >= 3:
            senders.add(receiver - 2)
        edges.extend((s, receiver) for s in sorted(senders))
    return tuple(edges)


@dataclass(frozen=True)
class SenderConfig:
    period_s: float = 0.1
    max_frequency_hz: float = 10.0
    delay_s: float = 0.0
    jitter_s: float = 0.0
    loss_probability: float = 0.0
    bandwidth_mbps: float | None = (
        None  # None = infinite-bandwidth mathematical reference
    )
    extra_payload_bytes: int = 0
    burst_steps: tuple = ()  # inclusive (first,last) model-step intervals

    def __post_init__(self):
        for key in (
            "period_s",
            "max_frequency_hz",
            "delay_s",
            "jitter_s",
            "loss_probability",
        ):
            if not math.isfinite(getattr(self, key)):
                raise ValueError(f"Nonfinite {key}")
        if (
            self.period_s <= 0
            or self.max_frequency_hz <= 0
            or self.delay_s < 0
            or self.jitter_s < 0
        ):
            raise ValueError("Invalid network time/frequency")
        if not 0 <= self.loss_probability <= 1:
            raise ValueError("Invalid loss probability")
        if self.bandwidth_mbps is not None and (
            not math.isfinite(self.bandwidth_mbps) or self.bandwidth_mbps <= 0
        ):
            raise ValueError("Bandwidth must be positive or None")
        if (
            not isinstance(self.extra_payload_bytes, int)
            or self.extra_payload_bytes < 0
        ):
            raise ValueError("Invalid payload")
        if any(len(v) != 2 or v[0] < 0 or v[1] < v[0] for v in self.burst_steps):
            raise ValueError("Invalid burst interval")

    @property
    def effective_period(self):
        return max(self.period_s, 1 / self.max_frequency_hz)


@dataclass(frozen=True)
class Packet:
    sender_id: int
    receiver_id: int
    generated_step: int
    generated_time: float
    sequence_id: int
    prediction_base_step: int
    state_estimate: np.ndarray
    predicted_states: np.ndarray
    predicted_controls: np.ndarray
    payload_bytes: int
    phase: str = "control"

    @staticmethod
    def create(
        sender,
        receiver,
        step,
        time,
        sequence,
        base,
        states,
        controls,
        extra=0,
        phase="control",
    ):
        arrays = [
            np.array(states[0], dtype=float, copy=True),
            np.array(states, dtype=float, copy=True),
            np.array(controls, dtype=float, copy=True),
        ]
        if (
            arrays[1].shape != (21, 3)
            or arrays[2].shape != (20,)
            or not all(np.isfinite(a).all() for a in arrays)
        ):
            raise ValueError("Invalid packet trajectory")
        for a in arrays:
            a.setflags(write=False)
        return Packet(
            sender,
            receiver,
            step,
            float(time),
            sequence,
            base,
            *arrays,
            64 + sum(a.nbytes for a in arrays) + extra,
            phase,
        )


class Network:
    def __init__(self, method, configs=None, seed=0):
        self.edges = topology_edges(method)
        self.configs = configs or {i: SenderConfig() for i in range(8)}
        if set(self.configs) != set(range(8)):
            raise ValueError("Need configs for leader0 and followers1..7")
        if not isinstance(seed, int) or seed < 0:
            raise ValueError("Seed must be a nonnegative integer")
        self.seed = seed
        self.queue = []
        self.cache = {}
        self.events = []
        self.packets = []
        self.cache_arrival = {}
        self.busy_until = {i: 0.0 for i in range(8)}
        self.last_send = {i: -math.inf for i in range(8)}
        self.sequence = {i: 0 for i in range(8)}
        self.ticket = 0

    def due(self, sender, time):
        return (
            time - self.last_send[sender]
            >= self.configs[sender].effective_period - 1e-12
        )

    def emit(
        self, sender, step, time, base, states, controls, phase="control", attempt=0
    ):
        if not self.due(sender, time):
            return []
        self.last_send[sender] = time
        self.sequence[sender] += 1
        emitted = []
        cfg = self.configs[sender]
        for s, r in self.edges:
            if s != sender:
                continue
            packet = Packet.create(
                s,
                r,
                step,
                time,
                self.sequence[s],
                base,
                states,
                controls,
                cfg.extra_payload_bytes,
                phase,
            )
            emitted.append(packet)
            self.packets.append(packet)
            # Deterministic common random numbers indexed by sender,receiver,step and retry.
            rng = np.random.default_rng(
                np.random.SeedSequence([self.seed, s, r, step, attempt])
            )
            loss_draw, jitter_draw = rng.random(2)
            lost = loss_draw < cfg.loss_probability or any(
                a <= step <= b for a, b in cfg.burst_steps
            )
            serialization = (
                0.0
                if cfg.bandwidth_mbps is None
                else packet.payload_bytes * 8 / (cfg.bandwidth_mbps * 1e6)
            )
            start = max(time, self.busy_until[s])
            finish = start + serialization
            self.busy_until[s] = finish
            delay = max(0.0, cfg.delay_s + (2 * jitter_draw - 1) * cfg.jitter_s)
            arrival = finish + delay
            self.log(
                "send",
                time,
                packet,
                arrival_time=arrival,
                transmission_start=start,
                serialization_s=serialization,
                queue_wait_s=start - time,
                loss_draw=float(loss_draw),
            )
            self.log("transmit", start, packet, finish_time=finish)
            if lost:
                self.log(
                    "drop",
                    finish,
                    packet,
                    reason="burst"
                    if any(a <= step <= b for a, b in cfg.burst_steps)
                    else "random",
                )
            else:
                self.ticket += 1
                heapq.heappush(self.queue, (arrival, self.ticket, packet))
        return emitted

    def log(self, event, time, packet, **kwargs):
        self.events.append(
            dict(
                event=event,
                time_s=float(time),
                sender=packet.sender_id,
                receiver=packet.receiver_id,
                generated_step=packet.generated_step,
                generated_time=packet.generated_time,
                prediction_base_step=packet.prediction_base_step,
                sequence=packet.sequence_id,
                payload_bytes=packet.payload_bytes,
                phase=packet.phase,
                **kwargs,
            )
        )

    def deliver(self, time):
        while self.queue and self.queue[0][0] <= time + 1e-12:
            arrival, _, packet = heapq.heappop(self.queue)
            self.log("arrival", arrival, packet, processed_time=float(time))
            key = (packet.sender_id, packet.receiver_id)
            old = self.cache.get(key)
            if old and (packet.prediction_base_step, packet.sequence_id) <= (
                old.prediction_base_step,
                old.sequence_id,
            ):
                self.log("reject", time, packet, reason="duplicate_or_obsolete")
                continue
            if packet.generated_time > time + 1e-12:
                raise RuntimeError("Future packet")
            self.cache[key] = packet
            self.cache_arrival[key] = (arrival, float(time))
            self.log("cache_update", time, packet, arrival_time=arrival)

    def received(self, sender, receiver, time):
        packet = self.cache.get((sender, receiver))
        if packet is None:
            raise RuntimeError(f"No delivered message: {sender}->{receiver}")
        if packet.generated_time > time + 1e-12:
            raise RuntimeError("Future cache")
        return packet

    def aoi(self, sender, receiver, time):
        return time - self.received(sender, receiver, time).generated_time
