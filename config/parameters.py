import json
from dataclasses import dataclass
from pathlib import Path
import hashlib
import numpy as np

VEHICLE_CONFIG = Path(__file__).with_name("vehicles.json")


@dataclass(frozen=True)
class VehicleParameters:
    mass: float
    radius: float
    g: float
    friction: float
    efficiency: float
    drag: float
    tau: float


@dataclass(frozen=True)
class Parameters:
    raw: dict
    path: Path
    sha256: str

    def scalar(self, key):
        return float(self.raw[key][0, 0])

    @property
    def num_vehicles(self):
        return int(self.scalar("Num_veh"))

    @property
    def dt(self):
        return self.scalar("Tim_step")

    @property
    def num_steps(self):
        return int(self.scalar("Num_step"))

    def vehicle(self, index):
        return VehicleParameters(
            float(self.raw["Mass"][index, 0]),
            float(self.raw["R"][index, 0]),
            self.scalar("g"),
            self.scalar("f"),
            self.scalar("Eta"),
            float(self.raw["Ca"][index, 0]),
            float(self.raw["Tao"][index, 0]),
        )

    def bounds(self, index):
        return tuple(float(x) for x in self.raw["Torquebound"][index])


def load_parameters(path=VEHICLE_CONFIG):
    path = Path(path).resolve()
    raw = {k: np.asarray(v) for k, v in json.loads(path.read_text()).items()}
    expected = {
        "Mass",
        "Tao",
        "Num_veh",
        "Tim_step",
        "Time_sim",
        "Num_step",
        "f",
        "Eta",
        "g",
        "Ca",
        "R",
        "AccMax",
        "AccMin",
        "Torquebound",
        "i",
    }
    if set(raw) != expected:
        raise ValueError(f"Parameter keys differ: {set(raw) ^ expected}")
    for k, value in raw.items():
        shape = (
            (7, 1)
            if k in {"Mass", "Tao", "Ca", "R"}
            else (7, 2)
            if k == "Torquebound"
            else (1, 1)
        )
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid vehicle parameter {k}: {value.shape}")
        value.setflags(write=False)
    p = Parameters(raw, path, hashlib.sha256(path.read_bytes()).hexdigest())
    if (p.num_vehicles, p.dt, p.num_steps, p.scalar("Time_sim")) != (7, 0.1, 100, 10):
        raise ValueError("Expected seven-car, 0.1s, 100-row parameters")
    return p
