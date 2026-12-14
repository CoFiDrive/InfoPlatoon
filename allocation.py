"""Convex joint terminal allocation and conservative reachability bounds."""


import numpy as np

from tightened import E, Tightened

TRUST = 15.0


def reach_outer(x, vehicle, limits, target_speed=None):
    """Outer positions, exploiting monotone Euler dynamics on [0,40].
    If the terminal speed is fixed, also intersect with a backward speed
    envelope using the physical torque bounds over the whole horizon.
    """
    a = b = np.array(x)
    speed_l, speed_u = [x[1]], [x[1]]
    dt = 0.1
    for _ in range(20):
        a = E.discretize_dynamics(a, limits[0], vehicle, dt)
        b = E.discretize_dynamics(b, limits[1], vehicle, dt)
        a[1] = max(0, a[1])
        b[1] = min(40, b[1])
        speed_l.append(a[1])
        speed_u.append(b[1])
    if target_speed is not None:
        gain = vehicle.efficiency / (vehicle.mass * vehicle.radius)
        amin = (
            gain * limits[0]
            - vehicle.drag / vehicle.mass * 40**2
            - vehicle.g * vehicle.friction
        )
        amax = gain * limits[1] - vehicle.g * vehicle.friction
        remaining = dt * np.arange(20, -1, -1)
        speed_l = np.maximum(speed_l, target_speed - remaining * amax)
        speed_u = np.minimum(speed_u, target_speed - remaining * amin)
    return np.array([x[0] + dt * sum(speed_l[:20]), x[0] + dt * sum(speed_u[:20])])


OPTIONS = {
    "ipopt.tol": 1e-9,
    "ipopt.constr_viol_tol": 1e-9,
    "ipopt.max_iter": 2000,
    "ipopt.print_level": 0,
    "ipopt.sb": "yes",
    "print_time": False,
    "error_on_fail": False,
    "ipopt.nlp_scaling_method": "none",
    "ipopt.bound_relax_factor": 0.0,
    "ipopt.acceptable_iter": 0,
}


def equilibrium(v, vehicle):
    return (
        vehicle.radius
        / vehicle.efficiency
        * (vehicle.drag * v * v + vehicle.mass * vehicle.g * vehicle.friction)
    )
