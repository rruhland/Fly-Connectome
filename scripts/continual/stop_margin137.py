"""Additional pitch feedback from public observations only. Counts from home."""
from math import isfinite

WIDTH = 24


def raw(weights, proposed, rate, reference, q, dq):
    """Supply a continuous residual before the existing position and slew envelope."""
    if (len(weights) != WIDTH or any(len(x) != 3 for x in (proposed, rate, reference, q, dq)) or
            not all(isfinite(x) for x in (*weights, *proposed, *rate, *reference, *q, *dq))):
        raise ValueError("expected finite pitch feedback and learned coefficients")
    gap = [t+u-y for t, u, y in zip(reference, proposed, q, strict=True)]
    active = min(1.5, sum(x*x for x in gap)/1024.)
    mean_gap = sum(gap)/3.
    mean_motion = sum(dq)/3.
    out = []
    for j in range(3):
        features = (gap[j]/24., dq[j]/9., proposed[j]/12., rate[j]/12.,
                    mean_gap/24., mean_motion/9., active*gap[j]/24., active*mean_gap/24.)
        z = sum(weights[8*j+k]*v for k, v in enumerate(features))
        out.append(proposed[j]+max(-4., min(4., z)))
    return out


def remove_feedback(weights):
    """Keep only the current and preceding proposed rate inputs of the extra readout."""
    return [w if i % 8 in (2, 3) else 0. for i, w in enumerate(weights)]
