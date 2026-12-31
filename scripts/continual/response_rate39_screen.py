"""CL2039. First response transfer screen with independent future releases."""
import argparse
import json
from time import process_time

import numpy as np

from . import field_rates_score as audit
from .response_rate39_practice import ROOT, bank, initial, play, rate
from .pitch_field import common_heights, streak
from . import field_court as c

ROLES = ("original", "stock", "unconditional", "conditional", "zero", "reversed")


def models():
    params = {}
    with (np.load(ROOT / "conditional.npz", allow_pickle=False) as trained,
          np.load(ROOT / "unconditional.npz", allow_pickle=False) as ablated):
        np.testing.assert_array_equal(trained["indices"], ablated["indices"])
        np.testing.assert_array_equal(trained["metrics"][:, 2:8], ablated["metrics"][:, 2:8])
        params["conditional"] = trained["params"]
        params["unconditional"] = ablated["params"]
    params.update(zero=params["conditional"], reversed=params["conditional"],
                  original=initial(), stock=np.zeros(rate.DIM))
    return params


def grade(data, weights, times):
    result, u, q, p, (dense, on) = play(data, weights, times, trace=True)
    command = audit.motion(u)
    measured = audit.motion(q)
    stop = np.max((np.arange(on.shape[1])+1)*on, axis=1)
    for i in range(len(result)):
        samples = dense[i, :stop[i]]
        hits = c.contacts(samples)
        heights = common_heights(samples, c)
        assert streak(hits, heights, .045) == result[i, 1]
        assert streak(hits, heights, .050) == result[i, 2]
        assert audit.sequence(hits) == result[i, 3]
    return np.column_stack([result[:, 1:4], on.any(axis=1), command, measured])


def summarize(rows):
    powers = rows[:, 0].astype(int)
    def count(k):
        x = rows[:, k].astype(int)
        return [int(x.sum()), *[int((x >= n).sum()) for n in (1, 2, 3, 4, 8)]]
    return dict(n=len(rows), active=int(rows[:, 3].sum()), power=count(0), strict=count(1),
                conventional=count(2), median=float(np.median(powers)), best=int(powers.max()),
                issued=rows[:, 4:8].mean(axis=0).tolist(), measured=rows[:, 8:12].mean(axis=0).tolist())


def change(a, b):
    x, y = a[:, 0], b[:, 0]
    return dict(total=int((x-y).sum()), gained=[int(((x >= n) & (y < n)).sum()) for n in range(1, 5)],
                lost=[int(((x < n) & (y >= n)).sum()) for n in range(1, 5)])


def review(data, metrics):
    flags = dict(all=np.ones(len(data.seed), bool), cold=data.dropped, warm=~data.dropped,
                 fast=(~data.dropped) & (data.timing > .33),
                 slow=(~data.dropped) & (data.timing < -.33))
    flags.update({group: data.seed % 4 == i for i, group in enumerate(bank.GROUPS)})
    results = {}
    for k, use in flags.items():
        results[k] = {role: dict(summarize(x[use]),
                                vs_original=change(x[use], metrics["original"][use]))
                      for role, x in metrics.items()}
    a = results["all"]
    def clears(key):
        reference = a["original"]["power"]
        x = a[key]["power"]
        return (max(x[2]-reference[2], x[3]-reference[3]) >= 3
                and reference[1]-x[1] <= .02*len(data.seed))
    ok = (clears("conditional") or clears("unconditional") or
          a["conditional"]["power"][2] >= max(a["original"]["power"][2],
                                               a["reversed"]["power"][2]+5))
    return dict(groups=results, paired=ok,
                contrasts={k: change(metrics["conditional"], metrics[k])
                           for k in ("unconditional", "zero", "reversed")})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--review", action="store_true")
    args = parser.parse_args()
    start = process_time()
    data = bank.Bank.read("screen")
    path = ROOT / "screen-out.npz"
    if not args.review:
        values = models()
        chunks = np.arange(len(data.seed)).reshape(-1, 96)
        metrics = {}
        for k in ROLES:
            multiplier = dict(conditional=1., reversed=-1.).get(k, 0.)
            metrics[k] = np.vstack([grade(data.take(ix), values[k], data.timing[ix]*multiplier)
                                    for ix in chunks])
        if args.record and not path.exists():
            with path.open("xb") as stream:
                np.savez_compressed(stream, **metrics)
    with np.load(path, allow_pickle=False) as result:
        if not args.review:
            for k, v in metrics.items():
                np.testing.assert_array_equal(v, result[k])
        for k in ("zero", "reversed"):
            np.testing.assert_array_equal(result[k][data.dropped], result["conditional"][data.dropped])
        report = review(data, dict(result))
    output = ROOT / "screen.json"
    encoded = json.dumps(report, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    if args.record and not output.exists():
        with output.open("xb") as stream:
            stream.write(encoded)
    assert output.read_bytes() == encoded
    for k, v in report["groups"]["all"].items():
        print(k, v["power"], v["strict"], np.round(v["measured"], 2))
    print("paired", report["paired"], "CPU s", round(process_time()-start, 3))


if __name__ == "__main__":
    main()
