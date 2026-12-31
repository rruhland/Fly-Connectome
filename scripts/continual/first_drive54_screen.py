"""CL2054. Reapply the acquired initial pitch direction to separate future offers."""
import argparse
import json
from time import process_time
import numpy as np
from . import first_drive54_fit as fit

ROOT = fit.ROOT
ROLES = ("original", "learned", "constant", "broken", "later")


def models():
    with np.load(ROOT/"fit.npz", allow_pickle=False) as x:
        return {k: None if k == "original" else x[k] for k in ROLES}


def screen():
    params = models()
    sensors = np.load(ROOT/"screen.npy", allow_pickle=False)
    values = {}
    for body in fit.bank.BODIES:
        data = fit.offers("screen", body)
        random = fit.evidence.draws(data)
        for j, gate in enumerate(fit.GATES):
            cue = sensors[:, j]
            ref = fit.original(cue, data)
            for role, theta in params.items():
                u = fit.motor.proposal(theta, cue[:, 1:], data.state, ref)
                u[cue[:, 0] >= fit.TICKS] = 0.
                score = np.vstack([fit.trial.verify(data.take(ix), body, random.take(ix), cue[ix], u[ix])
                                   for ix in np.arange(len(cue)).reshape(-1, 64)])
                values[f"{body}_{gate}_{role}"] = np.column_stack([score, u])
    return values


def summarize(x, ref):
    p = x[:, 1]
    def counts(k):
        vals = x[:, k]
        return [int(vals.sum()), *[int((vals >= n).sum()) for n in (1, 2, 3, 4, 8)]]
    def displaced(a, b):
        return [int(((a >= t) & (b < t)).sum()) for t in (1, 2, 3, 4)]
    result = dict(n=len(x), active=int(x[:, 6].sum()), combined=counts(1), combined50=counts(2),
                  changed=int(np.any(x[:, -3:] != ref[:, -3:], axis=1).sum()),
                  issued=x[:, 9:13].mean(0).tolist(), measured=x[:, 13:17].mean(0).tolist(),
                  coast=float(x[:, 8].mean()), first_mm=(x[:, 17:20].mean(0)*1000.).tolist(),
                  first_lift=int((x[:, 19] > .05).sum()),
                  first_both=int(((x[:, 19] > .05) & (x[:, 18] >= .045)).sum()),
                  gained=displaced(p, ref[:, 1]), lost=displaced(ref[:, 1], p))
    return result


def leverage():
    result = {}
    with np.load(ROOT/"fit.npz", allow_pickle=False) as records:
        for body in fit.bank.BODIES:
            for gate in fit.GATES:
                key = body+"_"+gate
                values = records[key]
                variation = values[:, 1:, 1]
                first = values[:, 1:, 19]
                result[key] = dict(n=len(values), active=int(values[:, 0, 6].sum()),
                    direction=int(((first.max(1) > .05) & (first.min(1) <= .05)).sum()),
                    varying_power=int((np.ptp(variation, axis=1) > 0).sum()),
                    varying_pair=int(((variation.max(1) >= 2) & (variation.min(1) < 2)).sum()),
                    first_span=float(1000.*np.ptp(first, axis=1).mean()),
                    possible_pairs=int((variation.max(1) >= 2).sum()),
                    original_pairs=int((values[:, 0, 1] >= 2).sum()))
    return result


def review(data):
    cues = np.load(ROOT/"screen.npy", allow_pickle=False)
    masks = {"all": np.ones(len(cues), bool), "shared": cues[:, 0, 0] < fit.TICKS,
             "earlier": (cues[:, 0, 0] < fit.TICKS) & (cues[:, 1, 0] < cues[:, 0, 0]),
             "same": (cues[:, 0, 0] < fit.TICKS) & (cues[:, 1, 0] == cues[:, 0, 0])}
    groups = {}
    for body in (*fit.bank.BODIES, "pooled"):
        source = fit.bank.BODIES if body == "pooled" else (body,)
        for gate in fit.GATES:
            for label, use in masks.items():
                def selected(k):
                    return np.vstack([data[f"{b}_{gate}_{k}"][use] for b in source])
                group = {k: summarize(selected(k), selected("original")) for k in ROLES}
                groups[f"{body}_{gate}_{label}"] = group
    primary = groups["pooled_earlier_all"]
    new, old = (primary[key] for key in ("learned", "original"))
    first = np.asarray(new["first_mm"])-old["first_mm"]
    gain = new["combined"][2]-old["combined"][2]
    passes = ((first[2] >= 15. or first[1] >= 1.) and new["combined"][2] >= .9*old["combined"][2]
              or gain >= 5 and new["combined"][1] >= .98*old["combined"][1])
    return dict(groups=groups, leverage=leverage(), paired=bool(passes))


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--record", action="store_true")
    arg.add_argument("--review", action="store_true")
    args = arg.parse_args()
    start = process_time()
    path = ROOT/"outcomes.npz"
    if not args.review:
        values = screen()
        if args.record and not path.exists():
            with path.open("xb") as stream:
                np.savez_compressed(stream, **values)
    with np.load(path, allow_pickle=False) as saved:
        if not args.review:
            for k, value in values.items():
                np.testing.assert_array_equal(value, saved[k])
        report = review(saved)
    payload = json.dumps(report, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    output = ROOT/"screen.json"
    if args.record and not output.exists():
        with output.open("xb") as stream:
            stream.write(payload)
    assert output.read_bytes() == payload
    print(report["leverage"])
    for gate in fit.GATES:
        for role, r in report["groups"]["pooled_"+gate+"_all"].items():
            print(gate, role, r["combined"], r["combined50"], np.round(r["first_mm"], 2),
                  r["first_lift"], r["first_both"], np.round([r["coast"], r["measured"][3]], 2))
    print("paired", report["paired"], "CPU s", round(process_time()-start, 3))


if __name__ == "__main__":
    main()
