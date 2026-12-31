"""CL2043. Fast comparison on unseen future offers with independent dense checks."""
import argparse
import json
from time import process_time
import numpy as np

from .response_smooth43_practice import verify, prior, bank, motor, ROOT


def models():
    with np.load(ROOT/"fit.npz", allow_pickle=False) as saved:
        return prior.models()["unconditional"], saved["params"]


def grade(matrix):
    def powers(j):
        x = matrix[:, j]
        return [int(x.sum()), *[int((x >= t).sum()) for t in (1, 2, 3, 4, 8)]]
    return dict(n=len(matrix), active=int(matrix[:, 6].sum()), combined=powers(1),
                combined50=powers(2), power=powers(3), coast=float(matrix[:, 8].mean()),
                issued=matrix[:, 9:13].mean(axis=0).tolist(),
                measured=matrix[:, 13:].mean(axis=0).tolist())


def review(values):
    sets = {}
    for body in (*bank.BODIES, "pooled"):
        include = bank.BODIES if body == "pooled" else (body,)
        sets[body] = {mode: grade(np.vstack([values[k+"_"+mode] for k in include]))
                      for mode in motor.MODES}
    reference = sets["pooled"]["unconditional"]
    def passes(row):
        return (row["combined"][2] >= reference["combined"][2]*.90 and
                row["combined"][3] >= reference["combined"][3]*.80 and
                row["coast"] <= reference["coast"]*.88 and
                row["measured"][3] <= reference["measured"][3]*1.05)
    decision = {k: passes(sets["pooled"][k]) for k in ("full", "repeated")}
    return dict(stats=sets, screen=decision, paired=any(decision.values()))


def simulate():
    params, theta = models()
    values = {}
    for body in bank.BODIES:
        data = bank.read("screen", body)
        for mode in motor.MODES:
            result = [verify(data.take(ix), body, params, theta, mode)
                      for ix in np.arange(len(data.seed)).reshape(-1, 64)]
            values[body+"_"+mode] = np.vstack(result)
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--review", action="store_true")
    args = parser.parse_args()
    start = process_time()
    output = ROOT / "screen-out.npz"
    if not args.review:
        values = simulate()
        if args.record and not output.exists():
            with output.open("xb") as stream:
                np.savez_compressed(stream, **values)
    with np.load(output, allow_pickle=False) as saved:
        if not args.review:
            for key, value in values.items():
                np.testing.assert_array_equal(value, saved[key])
        result = review(saved)
    encoded = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    path = ROOT/"screen.json"
    if args.record and not path.exists():
        with path.open("xb") as stream:
            stream.write(encoded)
    assert path.read_bytes() == encoded
    for body, grade in result["stats"].items():
        for mode, scores in grade.items():
            print(body, mode, scores["combined"], scores["combined50"], round(scores["coast"], 2),
                  np.round(scores["measured"], 2))
    print(result["screen"], result["paired"], "CPU s", round(process_time()-start, 3))


if __name__ == "__main__":
    main()
