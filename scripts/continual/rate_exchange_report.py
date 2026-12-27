"""CL1937. Simulator-independent summary of the archived paired comparisons."""
import gzip
import json
from pathlib import Path
import numpy as np
from .rate_exchange import gates

ROOT = Path("artifacts/cl1937_rate_exchange")


def describe(n, base):
    change = n-base
    return dict(total=n.sum(), median=np.median(n), missed=(n == 0).sum(),
                reach=[(n >= k).sum() for k in (1, 2, 3, 4, 8)],
                gained=change.clip(min=0).sum(), displaced=(-change).clip(min=0).sum(),
                triples_lost=((base >= 3) & (n < 3)).sum(),
                triples_kept=((base >= 3) & (n >= 3)).sum())


def primary(g):
    baseline = np.array([a["n"][0] for a in g])
    report = dict(inactive=sum(a["start"] is None for a in g), base=describe(baseline, baseline))
    for name in gates(np.arange(2), 0, 1, 1):
        best, positive, negative, robust, protected = baseline.copy(), 0, 0, 0, 0
        opposite, live, fixed, stress = [], [], [], []
        count = 0
        for i, a in enumerate(g):
            if a["start"] is None:
                continue
            t, s, n = (np.asarray(a[k]) for k in ("times", "shifts", "n"))
            mask = gates(t, *a["cues"], a["cut"])[name]
            count += mask.sum()
            positive += (n[mask] > n[0]).sum()
            negative += (n[mask] < n[0]).sum()
            best[i] = n[mask].max(initial=n[0])
            keep = np.flatnonzero(mask[a["winners"]])
            robust += int(any(np.array(a["robust"])[keep+1]))
            protected += int(any(np.array(a["strict"])[keep+1]))
            for w in keep:
                j = a["winners"][w]
                inv = np.flatnonzero((t == t[j]) & (s == -s[j]).all(1))
                if len(inv):
                    opposite.append(n[inv[0]]-n[0])
                f = a["feedback"]
                live.append([f["live"][0]["n"][w]-n[0], f["live"][0]["changed"][w]])
                fixed.append(f["held"][0]["n"][w]-f["held"][1]["n"][w])
                stress.append([v[w+1]-v[0] for v in a["stress"].values()])
        change = best-baseline
        early = [a["i"] % 6 == 0 for a in g]
        report[name] = dict(legal=count, helpful=positive, harmful=negative, robust=robust,
                            protected=protected, oracle=describe(best, baseline),
                            first=[baseline[early].sum(), best[early].sum()],
                            extra_by_setup=[change[[a["i"]//6 == j for a in g]].sum() for j in range(4)],
                            reverse=[len(opposite), sum(d > 0 for d in opposite), sum(d < 0 for d in opposite)],
                            live_changed=sum(c > 0 for _, c in live),
                            live_gains=sum(d > 0 for d, c in live), held_gains=sum(d > 0 for d in fixed),
                            stress_gains=(np.array(stress).reshape(-1, 2) > 0).sum(0))
    return report


def changes(g, key, channel):
    base = np.array([r["original"]["low"][0][6] for r in g])
    low, high = (np.array([r[key][grade][channel] for r in g]) for grade in ("low", "high"))
    first = np.array([r["i"] % 6 == 0 for r in g])
    movement = None
    if channel < 2:
        m = np.array([r[key]["motion"][channel] for r in g if r[key]["motion"] is not None])
        movement = dict(turns=m[:, [0, 3]].sum(0), mean=m[:, [1, 2, 4, 5, 6]].mean(0))
    return dict(**describe(low[:, 6], base), first=low[first, 6].sum(), floor=low.min(1).sum(),
                high=high[:, 6].sum(), upper_floor=high.min(1).sum(), movement=movement)


def summary(result, trigger):
    data = {}
    for panel, rows in result["study"].items():
        report = data[panel] = dict(exchange=primary(rows))
        for role in ("mixed", "rehearsal"):
            g = [r for r in trigger["rows"] if r["panel"] == panel and r["role"] == role]
            assert len(g) == 48
            report[role] = {
                mode: {name: changes(g, mode, j) for j, name in enumerate(("live", "fixed", "tape"))}
                for mode in ("original", "delay", "confirm", "zero")}
    return data


def main():
    def read(name):
        return json.loads(gzip.decompress((ROOT/name).read_bytes()))
    result = summary(read("results.json.gz"), read("trigger.json.gz"))
    with (ROOT/"summary.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False, default=lambda x: x.tolist())
        f.write("\n")


if __name__ == "__main__":
    main()
