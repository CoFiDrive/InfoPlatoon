"""Scheduled outages and local plan acceptance."""

import heapq


import numpy as np

import execution

from ack_network import AckNetwork
from losses import ImpairedNetwork


def in_window(arrival, origin, start, end):
    return round(origin + start, 12) <= round(arrival, 12) < round(origin + end, 12)


class Scheduled(ImpairedNetwork):
    """Match physical directed deliveries; data and ACK directions are explicit."""

    windows = ()
    origin = None

    def deliver(self, now):
        if self.control_active:
            if self.origin is None:
                self.origin = now
                for edge, kind, a, b in self.windows:
                    self.journal.record(
                        "prep_outage",
                        edge=edge,
                        packet_kind=kind,
                        start=round(now + a, 12),
                        end=round(now + b, 12),
                    )
            for queue, kind in ((self.queue, "data"), (self.ack_queue, "ack")):
                keep = []
                for arrival, ticket, p in queue:
                    edge = (
                        (p.sender_id, p.receiver_id)
                        if kind == "data"
                        else (p["sender"], p["receiver"])
                    )
                    lost = arrival <= now + 1e-12 and any(
                        (e is None or edge == e)
                        and (typ == kind or typ == "both")
                        and in_window(arrival, self.origin, a, b)
                        for e, typ, a, b in self.windows
                    )
                    if lost:
                        if kind == "data":
                            self.log(
                                "drop",
                                now,
                                p,
                                reason="scheduled_outage",
                                scheduled_arrival=arrival,
                            )
                        self.journal.record(
                            "prep_drop", edge=edge, packet_kind=kind, arrival=arrival
                        )
                    else:
                        keep.append((arrival, ticket, p))
                if len(keep) != len(queue):
                    queue[:] = keep
                    heapq.heapify(queue)
        return AckNetwork.deliver(self, now)


class Acceptance(execution.Tightened):
    injections = {}

    def bind(self, observer, network, epoch, now, leader):
        self.epoch = epoch
        self.network = network
        return super().bind(observer, network, epoch, now, leader)

    def solve(self, *args):
        u, x, record = super().solve(*args)
        if record["success"] and self.injections.get(self.epoch) == self.j + 1:
            record = dict(record, success=False, experimental_rejection=True)
            self.network.journal.record(
                "experimental_candidate_rejection",
                step=self.epoch,
                vehicle=self.j + 1,
                ipopt_status=record["return_status"],
                original_solver_accepted=True,
                max_violation=record["constraint_violation"],
                candidate=u,
            )
        return u, x, record


def profile(steps, speed, segments=()):
    """Public kinematics using original right-endpoint Leader integration.

    The 2 m/s² magnitude is an experiment envelope from the original
    prescribed profile, not an identified Leader braking actuator limit.
    """
    n = steps + 21
    a = np.zeros(n)
    for begin, end, peak in segments:
        if not 1 <= begin < end <= n or abs(peak) > 2 or np.any(a[begin:end]):
            raise ValueError("unsupported_segment")
        a[begin:end] = peak * np.sin(np.linspace(0, np.pi, end - begin)) ** 2
    v = speed + 0.1 * np.cumsum(a)
    if np.any(v < -1e-10) or np.any(v > 40):
        raise ValueError("leader_speed_domain")
    v = np.maximum(v, 0)
    p = np.r_[0, 0.1 * np.cumsum(v[1:])]
    return np.column_stack((p, v, a))


def preview(ref, k):
    if k < 0 or k + 21 > len(ref):
        raise ValueError("reference_preview_unavailable")
    return ref[k : k + 21]
