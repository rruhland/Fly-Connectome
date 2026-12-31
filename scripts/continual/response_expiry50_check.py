"""CL2050. Compare simulated refresh sequences with earlier withheld public sequences."""
import argparse
import json
import numpy as np
from . import response_expiry50_sensor as model
from .response_expiry50_view import interval_counts
from .response_expiry50_sensor import ROOT


def describe(sample):
    a = sample.reshape(-1, 60, 8)
    enabled, fresh = a[:, :, 0] > 0., a[:, :, 1] > 0.
    events = interval_counts(enabled, fresh, a[:, :, 4])
    n = events[:, 0].sum()
    size = int(enabled.sum()-enabled.any(1).sum())
    return dict(enabled=size, fresh=int(n), fresh_rate=float(n/size),
                spacing_ms=float(1.e3*events[:, 1].sum()/n),
                gaps=events[:, 2:6].sum(0).astype(int).tolist(),
                final_repeats=float(events[enabled.any(1), -1].mean()))


def diagnostics():
    samples = np.load(ROOT/"cues.npy", allow_pickle=False)
    archive = json.loads((ROOT/"screen.json").read_bytes())["groups"]
    results = dict(fitted=describe(samples[:, :16]), withheld=describe(samples[:, 16:]))
    for label, groups in archive.items():
        results[label] = {k: groups["pooled"]["unconditional"][k] for k in
                          ("fresh_rate", "spacing_ms", "gaps", "final_repeats")}
    # Descriptive ablation after inspecting the locked Brier-score comparison.
    a, b = model.transitions(samples[:, :16])
    x, y = model.transitions(samples[:, 16:])
    age = np.empty(85)
    for i in range(len(age)):
        order = np.argsort(np.abs(a[:, 3]*1.e3-2*i), kind="stable")
        age[i] = b[order[:model.SIZE], 1].mean()
    group, index = model.buckets(x[:, 3], x[:, 5], x[:, 6])
    full = model.tables()[0][group, index, :, 0].mean(1)
    brier = lambda p: float(np.mean((p-y[:, 1])**2))
    results["exploratory_brier"] = dict(fitted_constant=brier(b[:, 1].mean()),
                                        age_only=brier(age[index]), approach=brier(full))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = diagnostics()
    print(result)
    path = ROOT/"refresh.json"
    payload = json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    if args.record and not path.exists():
        with path.open("xb") as stream:
            stream.write(payload)
    assert payload == path.read_bytes()


if __name__ == "__main__":
    main()
