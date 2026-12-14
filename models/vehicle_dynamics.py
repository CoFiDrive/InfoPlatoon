"""Numeric and CasADi forms of VehicleDynamic.m (explicit Euler)."""
import numpy as np
import casadi as ca


def equilibrium_torque(velocity, params):
    return (
        params.radius
        / params.efficiency
        * (params.drag * velocity**2 + params.mass * params.g * params.friction)
    )


def vehicle_dynamics(state, control, params):
    p, v, torque = state
    return np.array(
        [
            v,
            (
                params.efficiency * torque / params.radius
                - params.drag * v**2
                - params.mass * params.g * params.friction
            )
            / params.mass,
            (control - torque) / params.tau,
        ],
        dtype=float,
    )


def discretize_dynamics(state, control, params, dt):
    p, v, torque = np.asarray(state, dtype=float).reshape(3)
    return np.array(
        [
            p + v * dt,
            v
            + 1
            / params.mass
            * (
                params.efficiency * torque / params.radius
                - params.drag * v**2
                - params.mass * params.g * params.friction
            )
            * dt,
            torque - 1 / params.tau * torque * dt + 1 / params.tau * control * dt,
        ]
    )


def symbolic_step(state, control, params, dt):
    p, v, torque = state[0], state[1], state[2]
    return ca.vertcat(
        p + v * dt,
        v
        + 1
        / params.mass
        * (
            params.efficiency * torque / params.radius
            - params.drag * v**2
            - params.mass * params.g * params.friction
        )
        * dt,
        torque - 1 / params.tau * torque * dt + 1 / params.tau * control * dt,
    )


def predict_states(state, controls, params, dt):
    controls = np.asarray(controls, dtype=float).reshape(-1)
    states = np.empty((len(controls) + 1, 3))
    states[0] = np.asarray(state).reshape(3)
    for k, u in enumerate(controls):
        states[k + 1] = discretize_dynamics(states[k], u, params, dt)
    return states


def symbolic_prediction(state, controls, params, dt, horizon):
    states = [state]
    for k in range(horizon):
        states.append(symbolic_step(states[-1], controls[k], params, dt))
    return ca.horzcat(*states).T
