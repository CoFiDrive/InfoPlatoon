"""ACK after cache commit, latest-value ARQ and capacity-aware heartbeats.
Original random link parameters remain intact. bounded_worst is a separately labelled fixture.
ACK travels on a reverse simulated link using the receiver's original sender configuration.
"""
import heapq, math
import numpy as np
from communication.v2v import Network, Packet
from robust.network import BoundedPacket
from timed_network import TimedNetwork


class AckNetwork(TimedNetwork):
    ACK_BYTES = 64
    HEARTBEAT_STEPS = 2

    def __init__(self, *args, channel_mode="original_random", **kwargs):
        super().__init__(*args, **kwargs)
        if channel_mode not in ("original_random", "bounded_worst"):
            raise ValueError("unknown_channel_mode")
        self.channel_mode = channel_mode
        # Only reorder unicast transmissions within a batch. No in-flight preemption.
        self.edges = tuple(
            sorted(self.edges, key=lambda e: (e[0], e[1] != e[0] + 1, e[1]))
        )
        self.ack_queue = []
        self.pending = {}
        self.confirmed = {}
        self.ack_log = []
        self.contract_events = []
        self.outcome_counts = {}
        self.loss_streak = {}
        self.max_streak = {}
        self.last_emit_step = {}
        self.model_step = 0
        self.data_bytes = 776  # verified against Packet.create on each emission
        self.service_steps = {}
        self.admission_log = []
        self.control_active = False
        self.last_poll = None
        self.poll_log = []
        for s in self.triggers:
            cfg = self.configs[s]
            fanout = sum(a == s for a, b in self.edges)
            # Reserve original worst 10Hz incoming ACK traffic, plus data batch airtime.
            incoming = sum(b == s for a, b in self.edges)
            ack_load = (
                0
                if cfg.bandwidth_mbps is None
                else incoming
                * self.ACK_BYTES
                * 8
                * cfg.max_frequency_hz
                / (cfg.bandwidth_mbps * 1e6)
            )
            batch = (
                0
                if cfg.bandwidth_mbps is None
                else fanout * self.data_bytes * 8 / (cfg.bandwidth_mbps * 1e6)
            )
            if ack_load >= 1:
                raise ValueError("ACK_bandwidth_overload")
            period = max(cfg.effective_period, batch / (1 - ack_load))
            self.service_steps[s] = max(1, math.ceil(period / 0.1 - 1e-12))
            if self.service_steps[s] > self.HEARTBEAT_STEPS:
                raise ValueError("heartbeat_capacity_not_supported")

    def due(self, sender, now):
        period = max(
            self.configs[sender].effective_period,
            0.1 * self.service_steps.get(sender, 1),
        )
        return now - self.last_send[sender] >= period - 1e-12

    def next_due(self, sender):
        return self.last_send[sender] + max(
            self.configs[sender].effective_period, 0.1 * self.service_steps[sender]
        )

    def reason(self, sender, step, raw, phase):
        if phase == "startup":
            return "startup_retry"
        if raw["decision"]:
            return "event_trigger"
        edges = [e for e in self.edges if e[0] == sender]
        pending = any(
            e not in self.confirmed or self.confirmed[e]["base_step"] < step - 2
            for e in edges
        )
        if pending:
            return "unconfirmed_latest_value_retry"
        last = self.last_emit_step.get(sender)
        if last is None or step - last >= self.HEARTBEAT_STEPS:
            return "heartbeat"
        return None

    def ready_model(self, sender, step, phase):
        if phase == "startup":
            return True
        last = self.last_emit_step.get(sender)
        required = max(self.triggers[sender].minimum_steps, self.service_steps[sender])
        return last is None or step - last >= required

    def _channel(self, s, r, step, attempt, kind):
        cfg = self.configs[s]
        key = (kind, s, r)
        count = self.outcome_counts.get(key, 0)
        self.outcome_counts[key] = count + 1
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [self.seed, s, r, step, attempt] + ([] if kind == "data" else [538])
            )
        )
        a, b = rng.random(2)
        if self.channel_mode == "bounded_worst":
            lost = count % 2 == 0
            delay = cfg.delay_s + cfg.jitter_s
            cause = "bounded_B1_worst_delay"
        else:
            lost = a < cfg.loss_probability or any(
                lo <= step <= hi for lo, hi in cfg.burst_steps
            )
            delay = max(0.0, cfg.delay_s + (2 * b - 1) * cfg.jitter_s)
            cause = "original_random_or_burst"
        streak = self.loss_streak.get(key, 0) + 1 if lost else 0
        self.loss_streak[key] = streak
        self.max_streak[key] = max(streak, self.max_streak.get(key, 0))
        self.contract_events.append(
            dict(
                kind=kind,
                sender=s,
                receiver=r,
                step=step,
                lost=bool(lost),
                consecutive_losses=streak,
                within_B1=streak <= 1,
                delay_s=float(delay),
                mode=self.channel_mode,
                cause=cause,
            )
        )
        return bool(lost), float(delay), float(a)

    def emit(
        self, sender, step, now, base, states, controls, phase="control", attempt=0
    ):
        if sender not in self.triggers:
            return []
        self.model_step = step
        t = self.triggers[sender]
        P, b, innovation, gap = self.local_inputs.get(sender, (None, None, None, None))
        raw = (
            t.decide(step, now, states, P, b, innovation, gap)
            if phase != "startup"
            else dict(decision=True, reason="startup_retry")
        )
        reason = self.reason(sender, step, raw, phase)
        model = self.ready_model(sender, step, phase)
        wall = self.due(sender, now)
        decision = reason is not None and model and wall
        row = dict(
            session=self.session,
            sender=sender,
            model_step=step,
            model_time_s=0.1 * step,
            phase=phase,
            attempt=attempt,
            decision_monotonic_ns=round(now * 1e9),
            release_monotonic_ns=self.release_ns,
            raw_trigger=raw,
            raw_trigger_decision=bool(raw["decision"]),
            model_interval_ok=model,
            real_rate_ok=wall,
            decision=decision,
            reason=reason,
            network_sent=False,
            sequences=[],
            message_ids=[],
        )
        e = self.journal.record("send_decision", **row)
        row["event_id"] = e["event_id"]
        emitted = []
        if decision:
            if sender not in self.bound_to_send:
                raise ValueError("bound_missing_before_send")
            self.last_send[sender] = now
            self.sequence[sender] += 1
            for s, r in self.edges:
                if s != sender:
                    continue
                pkt = Packet.create(
                    s,
                    r,
                    step,
                    now,
                    self.sequence[s],
                    base,
                    states,
                    controls,
                    self.configs[s].extra_payload_bytes,
                    phase,
                )
                pkt = BoundedPacket(
                    **vars(pkt), estimation_bound=self.bound_to_send[sender].copy()
                )
                if pkt.payload_bytes != self.data_bytes:
                    raise ValueError("payload_capacity_assumption_changed")
                cfg = self.configs[s]
                serialization = (
                    0
                    if cfg.bandwidth_mbps is None
                    else pkt.payload_bytes * 8 / (cfg.bandwidth_mbps * 1e6)
                )
                start = max(now, self.busy_until[s])
                finish = start + serialization
                self.busy_until[s] = finish
                lost, delay, draw = self._channel(s, r, step, attempt, "data")
                arrival = finish + delay
                msg = f"{self.session}:{s}:{r}:{pkt.sequence_id}"
                self.pending[msg] = dict(
                    sender=s,
                    receiver=r,
                    base_step=base,
                    sequence=pkt.sequence_id,
                    message_id=msg,
                )
                self.log(
                    "send",
                    now,
                    pkt,
                    arrival_time=arrival,
                    transmission_start=start,
                    serialization_s=serialization,
                    queue_wait_s=start - now,
                    loss_draw=draw,
                    channel_mode=self.channel_mode,
                )
                self.log("transmit", start, pkt, finish_time=finish)
                if lost:
                    self.log("drop", finish, pkt, reason=self.channel_mode)
                else:
                    self.ticket += 1
                    heapq.heappush(self.queue, (arrival, self.ticket, pkt))
                emitted.append(pkt)
                self.packets.append(pkt)
            t.sent(emitted[0], step, now)
            self.last_emit_step[sender] = step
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

    def _make_ack(self, p, commit):
        s, r = p.receiver_id, p.sender_id
        cfg = self.configs[s]
        start = max(commit, self.busy_until[s])
        serial = (
            0
            if cfg.bandwidth_mbps is None
            else self.ACK_BYTES * 8 / (cfg.bandwidth_mbps * 1e6)
        )
        finish = start + serial
        self.busy_until[s] = finish
        lost, delay, draw = self._channel(s, r, p.generated_step, p.sequence_id, "ack")
        ack = dict(
            session=self.session,
            sender=s,
            receiver=r,
            data_sender=r,
            data_receiver=s,
            base_step=p.prediction_base_step,
            sequence=p.sequence_id,
            message_id=f"{self.session}:{r}:{s}:{p.sequence_id}",
            cache_commit_time=commit,
            ack_send_time=start,
            ack_finish_time=finish,
            ack_arrival_time=finish + delay,
            bytes=self.ACK_BYTES,
            lost=lost,
            accepted=False,
            channel_mode=self.channel_mode,
        )
        self.ack_log.append(ack)
        self.journal.record("ACK_send", **ack)
        if not lost:
            self.ticket += 1
            heapq.heappush(self.ack_queue, (ack["ack_arrival_time"], self.ticket, ack))

    def deliver(self, now):
        if self.control_active:
            gap = None if self.last_poll is None else now - self.last_poll
            self.poll_log.append(
                dict(time=now, gap=gap, within_150ms=gap is None or gap <= 0.15 + 1e-12)
            )
            self.last_poll = now
            if gap is not None and gap > 0.15 + 1e-12:
                raise ValueError("cache_poll_contract_exceeded")
        # Reuse original data causality, ordering and duplicate rejection exactly.
        start = len(self.events)
        Network.deliver(self, now)
        for event in self.events[start:]:
            if event["event"] == "cache_update":
                p = self.cache[event["sender"], event["receiver"]]
                # Multiple deliveries for an edge in one pass may advance cache; ACK only final committed version.
                if p.sequence_id == event["sequence"]:
                    self._make_ack(p, now)
        while self.ack_queue and self.ack_queue[0][0] <= now + 1e-12:
            _, _, a = heapq.heappop(self.ack_queue)
            key = (a["data_sender"], a["data_receiver"])
            req = self.pending.get(a["message_id"])
            old = self.confirmed.get(key)
            valid = (
                a["session"] == self.session
                and req is not None
                and req["base_step"] == a["base_step"]
                and req["sequence"] == a["sequence"]
                and a["cache_commit_time"]
                <= a["ack_send_time"]
                <= a["ack_arrival_time"]
                <= now + 1e-12
            )
            newer = old is None or (a["base_step"], a["sequence"]) > (
                old["base_step"],
                old["sequence"],
            )
            a["ack_receive_time"] = now
            a["accepted"] = bool(valid and newer)
            a["rejection_reason"] = None if a["accepted"] else "unbound_or_obsolete_ACK"
            if a["accepted"]:
                self.confirmed[key] = dict(
                    base_step=a["base_step"],
                    sequence=a["sequence"],
                    message_id=a["message_id"],
                    observed_time=now,
                    cache_commit_time=a["cache_commit_time"],
                )
                for mid, r in list(self.pending.items()):
                    if (r["sender"], r["receiver"]) == key and (
                        r["base_step"],
                        r["sequence"],
                    ) <= (a["base_step"], a["sequence"]):
                        del self.pending[mid]
            self.journal.record("ACK_receive", **a)

    def all_confirmed(self):
        return all(edge in self.confirmed for edge in self.edges)
