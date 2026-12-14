"""Finite interval prediction for an uncommitted follower packet."""
import numpy as np
from models.vehicle_dynamics import discretize_dynamics, equilibrium_torque
from estimation.ekf import dynamics_jacobian
from observer import interval_image


def tube(packet, vehicle, input_limits, process, length, committed=False):
    center = np.array(packet["predicted_states"][0], dtype=float)
    bound = np.array(packet["estimation_bound"], dtype=float)
    lower, upper = -bound, bound.copy()
    centers = [center.copy()]
    lows = [lower.copy()]
    highs = [upper.copy()]
    commands = packet["predicted_controls"]
    for k in range(length):
        nominal = (
            commands[k] if k < len(commands) else equilibrium_torque(center[1], vehicle)
        )
        low, high = interval_image(
            *jacobian_interval(center, lower, upper, vehicle), lower, upper
        )
        # Set this flag only when exact execution of the full nominal sequence
        # has been established independently. This module grants no commitment.
        if not committed:
            scale = 0.1 / vehicle.tau
            low[2] += scale * (input_limits[0] - nominal)
            high[2] += scale * (input_limits[1] - nominal)
        lower = low + process[0]
        upper = high + process[1]
        center = discretize_dynamics(center, nominal, vehicle, 0.1)
        if np.isfinite([lower, upper, center]).all():
            centers.append(center.copy())
            lows.append(lower.copy())
            highs.append(upper.copy())
        else:
            raise ValueError("remote_tube_nonfinite")
    return tuple(map(np.array, (centers, lows, highs)))


def jacobian_interval(center, lower, upper, vehicle):
    a = dynamics_jacobian(center, vehicle, 0.1)
    b = a.copy()
    drag = 0.1 * vehicle.drag / vehicle.mass
    a[1, 1] -= drag * upper[1]
    b[1, 1] -= drag * lower[1]
    return a, b
