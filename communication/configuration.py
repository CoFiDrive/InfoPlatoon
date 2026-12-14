from dataclasses import dataclass
import json
from pathlib import Path
from communication.v2v import SenderConfig


@dataclass(frozen=True)
class NetworkConfig:
    seed: int
    senders: dict
    leader_mode: str = "baseline_preview"
    startup_timeout_s: float = 10.0

    def __post_init__(self):
        if self.leader_mode not in ("baseline_preview", "constant_velocity"):
            raise ValueError("Unknown Leader mode")
        if not 0 < self.startup_timeout_s < 1e6:
            raise ValueError("Invalid startup timeout")


def load_network_config(path):
    raw = json.loads(Path(path).read_text())
    senders = {
        i: SenderConfig(
            **(raw["default_sender"] | raw.get("senders", {}).get(str(i), {}))
        )
        for i in range(8)
    }
    return NetworkConfig(
        raw["seed"],
        senders,
        raw.get("leader_mode", "baseline_preview"),
        raw.get("startup_timeout_s", 10.0),
    )
