import time
import numpy as np
from dataclasses import replace
from ack_network import AckNetwork
from communication.cached_prediction import align_prediction
from communication.v2v import Packet


class TriggerProxy:
    def __init__(self, original, sender, params, mode, delta):
        self.original = original
        self.sender = sender
        self.params = params
        self.mode = mode
        self.delta = delta
        self.last_packet = None

    def __getattr__(self, k):
        return getattr(self.original, k)

    def decide(self, step, now, states, *unused):
        if self.mode == "periodic":
            return dict(
                decision=True, reason="periodic_request", error=None, threshold=None
            )
        if self.last_packet is None:
            return dict(
                decision=True,
                reason="static_first_packet",
                error=None,
                threshold=self.delta,
            )
        old = align_prediction(
            self.last_packet,
            step,
            None if self.sender == 0 else self.params.vehicle(self.sender - 1),
            0.1,
        )
        err = float(np.max(np.linalg.norm(states[1:, :2] - old[1:, :2], axis=1)))
        return dict(
            decision=err > self.delta,
            reason="static_trajectory_threshold",
            error=err,
            threshold=self.delta,
            last_base=self.last_packet.prediction_base_step,
        )

    def sent(self, packet, step, now):
        self.last_packet = packet
        return self.original.sent(packet, step, now)


class BenchmarkNetwork(AckNetwork):
    def __init__(self, method, cfg, trigger, params, journal, run_cfg):
        self.run_cfg = run_cfg
        self.epoch_counts = {}
        self.message_construction_ns = 0
        self.emit_ns = 0
        self.deliver_ns = 0
        super().__init__(
            method, cfg, trigger, params, journal, channel_mode="bounded_worst"
        )
        if run_cfg.get("channel") == "epoch_B1_random":
            self.channel_mode = "epoch_B1_random"
        if run_cfg["controller"] in ["periodic", "static"]:
            self.triggers = {
                s: TriggerProxy(
                    t,
                    s,
                    params,
                    run_cfg["controller"],
                    run_cfg.get("static_delta", 0.0),
                )
                for s, t in self.triggers.items()
            }
        original = Packet.create

        def measured(*a, **kw):
            start = time.perf_counter_ns()
            result = original(*a, **kw)
            self.message_construction_ns += time.perf_counter_ns() - start
            return result

        Packet.create = staticmethod(measured)

    def emit(self, *a, **kw):
        start = time.perf_counter_ns()
        try:
            return super().emit(*a, **kw)
        finally:
            self.emit_ns += time.perf_counter_ns() - start

    def deliver(self, *a, **kw):
        start = time.perf_counter_ns()
        try:
            return super().deliver(*a, **kw)
        finally:
            self.deliver_ns += time.perf_counter_ns() - start

    def _channel(self, s, r, step, attempt, kind):
        if self.channel_mode == "bounded_worst":
            return super()._channel(s, r, step, attempt, kind)
        cfg = self.configs[s]
        key = (kind, s, r)
        epochkey = (kind, s, r, step)
        index = self.epoch_counts.get(epochkey, 0)
        self.epoch_counts[epochkey] = index + 1
        seedkey = [self.seed, s, r, step, 0 if kind == "data" else 1, index, 561]
        rng = np.random.default_rng(np.random.SeedSequence(seedkey))
        a, b = rng.random(2)
        requested = bool(a < cfg.loss_probability)
        previous = self.loss_streak.get(key, 0)
        lost = requested and previous == 0
        delay = max(0.0, cfg.delay_s + (2 * b - 1) * cfg.jitter_s)
        streak = previous + 1 if lost else 0
        self.loss_streak[key] = streak
        self.max_streak[key] = max(streak, self.max_streak.get(key, 0))
        self.contract_events.append(
            dict(
                kind=kind,
                sender=s,
                receiver=r,
                step=step,
                attempt=attempt,
                epoch_index=index,
                seed_key=seedkey,
                draw=float(a),
                jitter_draw=float(b),
                requested_lost=requested,
                forced_delivery=bool(requested and previous > 0),
                lost=lost,
                delay_s=float(delay),
                consecutive_losses=streak,
                within_B1=streak <= 1,
                mode=self.channel_mode,
            )
        )
        return bool(lost), float(delay), float(a)


def configure(base, run):
    sc = run["scenario"]
    return replace(
        base,
        seed=sc["seed"],
        senders={
            s: replace(
                c,
                delay_s=c.delay_s * sc.get("delay_factor", 1.0),
                jitter_s=c.jitter_s * sc.get("delay_factor", 1.0),
                loss_probability=sc.get("loss_probability", c.loss_probability),
                burst_steps=()
                if run.get("channel") == "epoch_B1_random"
                else c.burst_steps,
            )
            for s, c in base.senders.items()
        },
    )
