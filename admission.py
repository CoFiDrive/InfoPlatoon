"""Isolated, non-actuating certificate/plan binding for subsequent review."""
from dataclasses import dataclass
import hashlib
import json


def digest(fields):
    return hashlib.sha256(
        json.dumps(
            fields, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


@dataclass(frozen=True)
class Binding:
    plan_id: str
    version: int
    start: int
    expiration: int
    terminal_digest: str
    certificate_digest: str


def bind(plan, evidence):
    if not (
        evidence["conditional_certificate"]
        and evidence["all_local_nlp"]
        and evidence["joint_pass"]
        and evidence["terminal_entry_pass"]
    ):
        raise ValueError("candidate_terminal_certificate_incomplete")
    if plan["expiration"] <= plan["start"]:
        raise ValueError("invalid_plan_lifetime")
    return Binding(
        plan["id"],
        plan["version"],
        plan["start"],
        plan["expiration"],
        digest(plan["terminal"]),
        digest(evidence),
    )


def verify(binding, plan, evidence, now, current_version):
    if (
        plan["version"] <= current_version
        or now != plan["start"]
        or now >= plan["expiration"]
    ):
        raise ValueError("stale_plan_or_epoch")
    if binding != bind(plan, evidence):
        raise ValueError("plan_certificate_identity_mismatch")
    return True
