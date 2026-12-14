"""sender-local triggers. No plant state, receiver cache or delivery outcome input."""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import numpy as np
from communication.cached_prediction import align_prediction


@dataclass(frozen=True)
class TriggerConfig:
    strategy: str = "ours"
    threshold: float = 0.01
    min_interval_s: float = 0.1
    max_interval_s: float = 0.3
    periodic_interval_s: float = 0.1
    age_threshold_s: float = 0.2
    uncertainty_threshold: float = 0.1
    uncertainty_gain: float = 2.0
    state_scales: tuple = (1.0, 1.0, 100.0)
    leader_scales: tuple = (1.0, 1.0, 1.0)
    safety_gap_m: float = 5.0
    safety_enabled: bool = False
    sender_overrides: dict | None = None

    def __post_init__(self):
        if self.strategy not in ("periodic", "static", "aoi", "ours"):
            raise ValueError("Unknown trigger strategy")
        for key in (
            "threshold",
            "min_interval_s",
            "max_interval_s",
            "periodic_interval_s",
            "age_threshold_s",
            "uncertainty_threshold",
            "uncertainty_gain",
            "safety_gap_m",
        ):
            v = getattr(self, key)
            if not math.isfinite(v) or v < 0:
                raise ValueError(f"Invalid {key}")
        if (
            min(
                self.min_interval_s,
                self.max_interval_s,
                self.periodic_interval_s,
                self.age_threshold_s,
                self.uncertainty_threshold,
            )
            <= 0
        ):
            raise ValueError("Intervals/uncertainty threshold must be positive")
        if self.max_interval_s < self.min_interval_s:
            raise ValueError("max interval smaller than min interval")
        for scales in (self.state_scales, self.leader_scales):
            if len(scales) != 3 or not np.isfinite(scales).all() or np.min(scales) <= 0:
                raise ValueError("Invalid normalization")
        if self.sender_overrides and any(
            str(k) not in {str(i) for i in range(8)} for k in self.sender_overrides
        ):
            raise ValueError("Unknown sender")

    def sender(self, index):
        from dataclasses import replace

        return replace(
            self,
            sender_overrides=None,
            **(self.sender_overrides or {}).get(str(index), {}),
        )


def load_trigger_config(path):
    return TriggerConfig(**json.loads(Path(path).read_text()))


class LocalTrigger:
    def __init__(self, sender, config, vehicle, dt, hardware_period):
        self.sender = sender
        self.config = config.sender(sender)
        self.vehicle = vehicle
        self.dt = dt
        self.minimum_steps = max(
            1, math.ceil(max(self.config.min_interval_s, hardware_period) / dt - 1e-10)
        )
        self.maximum_steps = math.floor(self.config.max_interval_s / dt + 1e-10)
        if self.maximum_steps < self.minimum_steps:
            raise ValueError(
                "Max silence incompatible with hardware/minimum interval grid"
            )
        self.last_packet = None
        self.last_time = None
        self.last_step = None

    def sent(self, packet, step, time):
        self.last_packet = packet
        self.last_step = step
        self.last_time = time

    def decide(
        self,
        step,
        time,
        prediction,
        covariance=None,
        error_bound=None,
        innovation=None,
        local_gap=None,
    ):
        c = self.config
        prediction = np.asarray(prediction, dtype=float)
        if prediction.shape != (21, 3) or not np.isfinite(prediction).all():
            raise ValueError("Invalid local prediction")
        scales = np.asarray(c.leader_scales if self.sender == 0 else c.state_scales)
        if covariance is not None:
            covariance = np.asarray(covariance, float)
            if (
                covariance.shape != (3, 3)
                or not np.isfinite(covariance).all()
                or np.linalg.eigvalsh(covariance).min() < -1e-10
            ):
                raise ValueError("Invalid covariance")
        uncertainty_kind = "none"
        uncertainty = 0.0
        if error_bound is not None:
            b = np.asarray(error_bound, float)
            if b.shape != (3,) or not np.isfinite(b).all() or (b < 0).any():
                raise ValueError("Invalid bound")
            uncertainty = float(np.sum((b / scales) ** 2))
            uncertainty_kind = "conditional_bound"
        elif covariance is not None:
            uncertainty = float(np.trace(covariance / np.outer(scales, scales)))
            uncertainty_kind = "ekf_covariance_proxy"
        elapsed_steps = step - self.last_step if self.last_step is not None else 0
        elapsed = time - self.last_time if self.last_time is not None else 0.0
        prediction_error = 0.0
        if self.last_packet is not None:
            shadow = align_prediction(self.last_packet, step, self.vehicle, self.dt)
            prediction_error = float(
                np.sqrt(np.mean(np.sum(((prediction - shadow) / scales) ** 2, axis=1)))
            )
        adaptive = (
            c.threshold / (1 + c.uncertainty_gain * uncertainty)
            if c.strategy == "ours"
            else c.threshold
        )
        reasons = []
        decision = False
        if self.last_packet is None:
            reasons = ["initial"]
            decision = True
        elif elapsed_steps < self.minimum_steps:
            reasons = ["minimum_interval"]
        else:
            if elapsed_steps >= self.maximum_steps:
                reasons.append("maximum_silence")
            if (
                c.safety_enabled
                and local_gap is not None
                and local_gap <= c.safety_gap_m
            ):
                reasons.append("estimated_gap_risk")
            if c.strategy == "periodic" and elapsed + 1e-12 >= c.periodic_interval_s:
                reasons.append("periodic")
            elif c.strategy == "aoi" and elapsed + 1e-12 >= c.age_threshold_s:
                reasons.append("sender_age_proxy")
            elif c.strategy in ("static", "ours"):
                if prediction_error >= adaptive:
                    reasons.append("prediction_change")
                if c.strategy == "ours" and uncertainty >= c.uncertainty_threshold:
                    reasons.append("estimation_uncertainty")
            decision = bool(reasons)
            if not reasons:
                reasons = ["hold"]
        return dict(
            sender=self.sender,
            step=step,
            time_s=time,
            strategy=c.strategy,
            prediction_error=prediction_error,
            uncertainty=uncertainty,
            uncertainty_kind=uncertainty_kind,
            normalized_covariance_trace=float(
                np.trace(covariance / np.outer(scales, scales))
            )
            if covariance is not None
            else None,
            innovation_norm=float(np.linalg.norm(innovation))
            if innovation is not None
            else None,
            threshold=adaptive,
            trigger_value=prediction_error - adaptive,
            decision=decision,
            reason="|".join(reasons),
            time_since_last_attempt_s=elapsed,
            steps_since_last_attempt=elapsed_steps,
            minimum_steps=self.minimum_steps,
            maximum_steps=self.maximum_steps,
            local_estimated_gap_m=local_gap,
        )
