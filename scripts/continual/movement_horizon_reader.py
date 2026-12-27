"""Offline three-axis travel estimates. Read numeric records only. No stop assessment."""
import argparse
import json
from importlib.resources import files
from pathlib import Path

import numpy as np

from .movement_horizon_monitor import ReceiptMonitor, ROLES


def example():
    return {"movements": [
        {"id": "example", "increments": [[2, 0, -2], [1, 1, -1], [0, 0, 0], [0, 0, 0]],
         "encoders": [[0, 0, 0], [0, 0, 0], [1, 0, -1], [3, 1, -2], [3, 1, -3]]}]}


def counts(a):
    x = np.asarray(a)
    if (x.ndim != 2 or x.shape[1] != 3 or x.dtype.kind not in "iuf"
            or not np.isfinite(x).all() or not np.equal(x, np.rint(x)).all()):
        raise ValueError("Expected rows of three finite whole counts")
    return x.astype(float)


def review(data, weights):
    if not isinstance(data, dict) or not isinstance(data.get("movements"), list):
        raise ValueError("Provide a chronological list named movements")
    reader = ReceiptMonitor(np.array(weights["broad"]), np.array(weights["goal"]))
    result = []
    for item in data["movements"]:
        if not isinstance(item, dict):
            raise ValueError("Expected a movement record")
        u, q = counts(item["increments"]), counts(item["encoders"])
        if len(q) != len(u)+1 or not len(u):
            raise ValueError("One more encoder sample than issued increments is required")
        reader.start()
        estimates = []
        for x, change in zip(q[:-1], u, strict=True):
            forecast = reader.observe(x, change)
            estimates.append({str(k): v.tolist() for k, v in forecast.items()})
        reader.finish(q[-1])
        result.append(dict(id=item.get("id", len(result)), forecasts=estimates))
    return dict(units="maximum joint travel in counts assuming no further writes",
                notice="Offline estimates only. Motion can persist after a quiet reading.",
                roles=ROLES, movements=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_mutually_exclusive_group(required=True)
    args.add_argument("--example", action="store_true", help="Print a synthetic input example")
    args.add_argument("--input", type=Path, help="Path to a saved numeric JSON file")
    options = parser.parse_args()
    if options.example:
        print(json.dumps(example(), indent=2))
        return
    weights = json.loads(files(__package__).joinpath("weights.json").read_text(encoding="utf8"))
    try:
        output = review(json.loads(options.input.read_text(encoding="utf8")), weights)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(output, allow_nan=False))
