import numpy as np


def select_weights(nbs, reads, history, cfg, base, scales):
    weights = []
    quality = []
    for i, (nb, rd) in enumerate(zip(nbs, reads)):
        if cfg["controller"] != "precision":
            weights.append(base)
            quality.append(
                dict(**rd, effective_weight=base, online_quality_evaluation=False)
            )
            continue
        old = history.get(i)
        held = 0.0 if old is None else old["held"]
        new = old is None or rd["sequence"] != old["sequence"]
        revision = None
        if old is not None and new:
            delta = rd["step"] - old["step"]
            held = (
                float(
                    np.linalg.norm(
                        (nb[0, :2] - old["prediction"][delta, :2])
                        / np.array(scales[:2])
                    )
                )
                if 0 <= delta <= 20
                else None
            )
            revision = held
        if new:
            history[i] = dict(
                sequence=rd["sequence"],
                step=rd["step"],
                prediction=nb.copy(),
                held=held,
            )
        bp = 0.5 * cfg["acceleration_budget"] * rd["AoI_s"] ** 2 / scales[0]
        bv = cfg["acceleration_budget"] * rd["AoI_s"] / scales[1]
        uncertainty = (
            cfg["sigma_revision"] ** 2
            + (held**2 if held is not None else 0.0)
            + bp**2
            + bv**2
        )
        weight = (
            base * cfg["sigma_revision"] ** 2 / uncertainty if held is not None else 0.0
        )
        weights.append(weight)
        quality.append(
            dict(
                **rd,
                effective_weight=weight,
                online_quality_evaluation=True,
                new_packet=new,
                revision_norm=revision,
                held_revision_norm=held,
                position_age_bound_normalized=bp,
                speed_age_bound_normalized=bv,
                uncertainty_proxy=uncertainty
            )
        )
    return weights, quality
