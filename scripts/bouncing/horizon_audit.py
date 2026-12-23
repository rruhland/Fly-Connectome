"""Score delayed endpoint fits on the same starts in saved command streams."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.continual.bounce_pitch import PITCH
from .label_audit import Audit, read


class Matched:
    """Retrospective inverse error, never a prediction of future motion."""

    def __init__(self, bank, lag, maximum=3):
        self.lag = lag
        self.maximum = maximum
        self.stride = bank.stride
        self.models = [Audit(bank, lag) for _ in range(maximum + 1)]
        self.rows = []

    def drop(self, feedback, **kwargs):
        if not len(feedback):
            return
        data = np.asarray(feedback, float)
        if (data.shape != (len(data), 3, 5) or not np.isfinite(data).all() or
                not np.allclose(data[1:, 1], data[:-1, 2], atol=1.e-8, rtol=0.)):
            raise ValueError("Expected continuous acknowledged joint history")
        q, ref, issued = data.transpose(1, 0, 2)
        actions = (issued - ref) / self.stride
        motion = np.diff(q, axis=0, prepend=q[:1]) / (2 * self.stride)
        # Each independent fit processes actions in order and sees only
        # completed intervals. Drop the same unmatched tail for every fit.
        for delay, fit in enumerate(self.models):
            local = [np.zeros_like(fit.g), np.zeros_like(fit.b)]
            for i in range(len(q) - self.maximum - self.lag):
                j = i + self.lag + delay
                x = np.stack(((q[j] - ref[i]) / (2 * self.lag * self.stride),
                              motion[j], (q[i] - ref[i]) / self.stride, motion[i],
                              np.zeros(5), actions[i-1] if i else np.zeros(5)))
                errors = fit.inverse(x, actions[i], local)
                active = abs(np.degrees((issued[i] - ref[i])[PITCH])) > .13
                self.rows.append((delay, i, active, errors))


def report(rows):
    groups = defaultdict(list)
    for delay, i, active, errors in rows:
        for name, mask in (("all", np.ones_like(active)), ("active", active),
                           ("opening_active", active & (i < 5))):
            if mask.any():
                groups[name, delay].append({k: v[mask] for k, v in errors.items()})
    result = {}
    for (name, delay), group in groups.items():
        metrics = {k: np.concatenate([row[k] for row in group]) for k in group[0]}
        result.setdefault(name, {})[delay] = dict(
            axes=len(metrics["online"]),
            **{k: round(float(v.mean()), 5) for k, v in metrics.items()})
    return result


def main():
    from .learner import CL694

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs="+", type=Path)
    cli.add_argument("--lag", type=int, default=1)
    args = cli.parse_args()
    bank = CL694().bank
    rows = []
    for path in args.paths:
        audit = Matched(bank, args.lag)
        read(audit, path)
        rows.extend(audit.rows)
    print(json.dumps(report(rows), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
