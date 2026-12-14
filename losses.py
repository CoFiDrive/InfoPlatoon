"""Packet loss and network outage simulation."""

import heapq


import engine as engine


class ImpairedNetwork(engine.BenchmarkNetwork):
    def _channel(self, sender, receiver, step, attempt, kind):
        _, delay, draw = super()._channel(sender, receiver, step, attempt, kind)
        event = self.contract_events[-1]
        lost = draw < self.run_cfg["iid_loss"]
        key = (kind, sender, receiver)
        previous = self.observed_streak.get(key, 0)
        streak = previous + 1 if lost else 0
        self.observed_streak[key] = streak
        event.update(
            lost=lost,
            requested_lost=lost,
            forced_delivery=False,
            consecutive_losses=streak,
            within_B1=streak <= 1,
            mode="iid_loss",
        )
        return lost, delay, draw

    def __init__(self, *args):
        super().__init__(*args)
        self.observed_streak = {}
        self.outage = None

    def deliver(self, now):
        duration = self.run_cfg["outage_duration"]
        if self.control_active and duration:
            if self.outage is None:
                start = round(now + 2.0, 12)
                self.outage = (start, round(start + duration, 12))
                self.journal.record("outage_window", start=start, end=self.outage[1])
            start, end = self.outage
            for queue, kind in ((self.queue, "data"), (self.ack_queue, "ack")):
                discarded = [
                    entry
                    for entry in queue
                    if start <= round(entry[0], 12) < end and entry[0] <= now + 1e-12
                ]
                for arrival, ticket, payload in discarded:
                    if kind == "data":
                        self.log(
                            "drop",
                            now,
                            payload,
                            reason="outage",
                            scheduled_arrival=arrival,
                        )
                    else:
                        self.journal.record(
                            "outage_ack_drop",
                            scheduled_arrival=arrival,
                            message_id=payload["message_id"],
                            bytes=payload["bytes"],
                        )
                if discarded:
                    tickets = {entry[1] for entry in discarded}
                    queue[:] = [entry for entry in queue if entry[1] not in tickets]
                    heapq.heapify(queue)
        return super().deliver(now)
