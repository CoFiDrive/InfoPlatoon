"""State estimation and bounded measurement feedback."""


import numpy as np
from estimation.ekf import EKF
from observer import SignedObserver


PRIOR = np.array([0.02, 0.015, 0.25])
PROCESS = np.array([0.0001, 0.0005, 0.005])
MEASUREMENT = np.array([0.01, 0.006])


def observer_bank(initial, params):
    return [
        SignedObserver(
            EKF(
                x - np.array([0.006, -0.004, 0.08]),
                np.diag(PRIOR**2),
                params.vehicle(i),
                0.1,
                np.diag(PROCESS**2),
                np.diag(MEASUREMENT**2),
            ),
            -PRIOR,
            PRIOR * 0.6,
            -PROCESS,
            PROCESS * 0.8,
            -MEASUREMENT * 0.7,
            MEASUREMENT,
        )
        for i, x in enumerate(initial)
    ]


def feedback(observers, truth, commands, rng, logger, epoch):
    for j, obs in enumerate(observers):
        measurement = obs.ekf.C @ truth[j] + rng.uniform(
            -MEASUREMENT * 0.7, MEASUREMENT
        )
        estimate = obs.step(commands[j], measurement)
        error = truth[j] - estimate
        logger.record(
            "signed_observer",
            epoch=epoch,
            vehicle=j + 1,
            estimate=estimate,
            lower=obs.lower,
            upper=obs.upper,
            measurement=measurement,
            applied_input=commands[j],
            ready=obs.ready,
            covered=bool(
                np.all(error >= obs.lower - 1e-10)
                and np.all(error <= obs.upper + 1e-10)
            ),
        )
        if not obs.ready:
            raise ValueError("observer_domain_not_ready")
