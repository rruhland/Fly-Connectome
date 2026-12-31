"""CL2050. Same launches, both optical models, and both strategies for each fit."""
import argparse
import json
from time import process_time
import numpy as np

from . import response_smooth43_screen as original
from .response_expiry50_practice import bank, verify, evidence, ROOT

MODES = ("unconditional", "independent", "independent_deferred", "empirical", "empirical_deferred")
SENSORS = ("independent", "empirical")


def models():
    base, old = original.models()
    with (np.load(ROOT/"fit.npz", allow_pickle=False) as empirical,
          np.load(bank.ROOT/"fit.npz", allow_pickle=False) as independent):
        np.testing.assert_array_equal(empirical["draws"], independent["draws"])
        np.testing.assert_array_equal(empirical["means"][0], independent["means"][0])
        return base, {"independent": old, "empirical": empirical["params"]}


def simulate():
    params, fits = models()
    rows = {}
    for body in bank.BODIES:
        data = bank.read("screen", body)
        random = evidence.draws(data)
        starts = None
        for sensor in SENSORS:
            for mode in MODES:
                candidate = fits.get(mode.split("_")[0], fits["independent"])
                values = [verify(data.take(ix), body, params, candidate,
                                 "unconditional" if mode == "unconditional" else "full",
                                 delay=mode.endswith("deferred"),
                                 draws=random.take(ix) if sensor == "empirical" else None)
                          for ix in np.arange(len(data.seed)).reshape(-1, 128)]
                result = np.vstack(values)
                if starts is not None:
                    np.testing.assert_array_equal(starts, result[:, 17])
                starts = result[:, 17]
                rows[f"{body}-{sensor}-{mode}"] = result
    return rows


def summarize(matrix):
    status = original.grade(matrix[:, :17])
    active = matrix[:, 6] > 0.
    fresh = matrix[:, 18].sum()
    return dict(status, spacing_ms=float(1.e3*matrix[:, 19].sum()/fresh),
                gaps=matrix[:, 20:24].sum(0).astype(int).tolist(),
                fresh_rate=float(fresh/np.sum((matrix[:, 7]-matrix[:, 17]-1)[active])),
                final_repeats=float(np.mean(matrix[active, 24])))


def review(values):
    scores = {}
    for sensor in SENSORS:
        scores[sensor] = groups = {}
        for panel in (*bank.BODIES, "pooled"):
            bodies = bank.BODIES if panel == "pooled" else (panel,)
            groups[panel] = {role: summarize(np.vstack([values[f"{body}-{sensor}-{role}"] for body in bodies]))
                             for role in MODES}
    target = scores["empirical"]["pooled"]
    ref = target["unconditional"]
    def passes(role):
        a, b = target[role]["combined"][2]/ref["combined"][2], target[role]["coast"]/ref["coast"]
        return ((role.startswith("empirical") and a >= .85 and b <= .85)
                or (role.endswith("deferred") and a >= .95 and b <= .90))
    decision = {k: passes(k) for k in MODES[1:]}
    return dict(groups=scores, screen=decision, paired=any(decision.values()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--review", action="store_true")
    args = parser.parse_args()
    start = process_time()
    path = ROOT/"screen-out.npz"
    if not args.review:
        data = simulate()
        if args.record and not path.exists():
            with path.open("xb") as stream:
                np.savez_compressed(stream, **data)
    with np.load(path, allow_pickle=False) as saved:
        if not args.review:
            for key, value in data.items():
                np.testing.assert_array_equal(value, saved[key])
        report = review(saved)
    encoded = json.dumps(report, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    output = ROOT/"screen.json"
    if args.record and not output.exists():
        with output.open("xb") as stream:
            stream.write(encoded)
    assert output.read_bytes() == encoded
    for sensor, groups in report["groups"].items():
        for k, row in groups["pooled"].items():
            print(sensor, k, row["combined"], row["combined50"], np.round([
                row["coast"], row["measured"][3], row["spacing_ms"], row["fresh_rate"]], 3), row["gaps"])
    print(report["screen"], report["paired"], "CPU s", round(process_time()-start, 3))


if __name__ == "__main__":
    main()
