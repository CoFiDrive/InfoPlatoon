"""Align only RECEIVED predictions. No sender state array is accepted here."""
import numpy as np
from models.vehicle_dynamics import discretize_dynamics, equilibrium_torque


def align_prediction(packet, current_step, vehicle, dt, horizon=20):
    offset = current_step - packet.prediction_base_step
    if offset < 0:
        raise ValueError("Prediction is from a future base step")
    values = [row.copy() for row in packet.predicted_states]
    needed = offset + horizon + 1
    for _ in range(len(values), needed):
        x = values[-1]
        if packet.sender_id == 0:
            # Leader extrapolation beyond transmitted preview: constant final velocity.
            values.append(np.array([x[0] + x[1] * dt, x[1], 0.0]))
        else:
            values.append(
                discretize_dynamics(x, equilibrium_torque(x[1], vehicle), vehicle, dt)
            )
    return np.array(values[offset:needed])
