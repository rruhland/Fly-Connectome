"""CL1887. Score retained prefixes. No simulator import or contact-conditioned fit."""
from pathlib import Path
import json
import numpy as np

from .subread_velocity import classify
from .subread_velocity_replay import PATHS, ROOT, DATA, read, digest

SUMMARY = ROOT / "summary.json"
HORIZONS = ("3", "5")
REQUIRE = ("8", "12", "16", "20", "age4")


def rank(positive, negative):
    """Rank probability over all pairings of the two correlated samples."""
    delta = np.subtract.outer(positive, negative)
    return float(((delta > 0) + .5*(delta == 0)).mean())


def quantiles(times):
    return [len(times), *np.percentile(times, (0, 25, 50, 75, 100)).tolist()] if times else [0]


def powers(cases):
    y = np.array([[r["paths"][p]["powers"] for p in PATHS] for r in cases])
    d = y-y[:, :1]
    return dict(total=y.sum(0), gained=d.clip(min=0).sum(0), lost=-d.clip(max=0).sum(0),
                offers=len(cases), active=sum(r["start"] is not None for r in cases),
                changed=[r["seed"] for r, a in zip(cases, y, strict=True) if np.ptp(a[:3])])


def values(rows, k, case):
    return np.array([[r["paths"][p]["samples"][k]["observed"][case] for p in PATHS]
                     for r in rows])


def calibration(rows, k):
    return values(rows, k, "16").mean(0)[:3]


def metrics(scores, labels):
    confusion = np.array([np.bincount(column, minlength=3) for column in labels.T])
    return dict(auc=rank(scores[:, 2], scores[:, 1]), mean=scores.mean(0), confusion=confusion,
                accuracy=float(np.trace(confusion[:3])/confusion[:3].sum()),
                per_path=np.diag(confusion[:3])/len(scores), neutral_cubic=confusion[3, 0])


def lead(rows, k):
    result = {}
    for p in PATHS:
        out = []
        for j in (1, 2):
            times = []
            for r in rows:
                path = r["paths"][p]
                if len(path["hits"]) > j and path["hits"][j][3] < r["deadline"]:
                    times.append(1000*(path["hits"][j][3]-path["samples"][k]["when"]))
            out.append(dict(ms=quantiles(times), before=sum(t > 0 for t in times),
                            spare_two=sum(t > 2000/30+1.e-7 for t in times)))
        result[p] = out
    return result


def observers(rows, k, priors):
    first = rows[0]["paths"]["base"]["samples"][k]["observed"]
    out = {}
    for case in first:
        score = values(rows, k, case)
        out[case] = metrics(score, classify(score, priors[k]))
    empty = np.zeros_like(score)
    out["neutral"] = metrics(empty, np.zeros_like(score, dtype=int))
    if k == "5":
        before = values(rows, "3", "16")
        out["freeze3"] = metrics(before, classify(before, priors["3"]))
    return dict(n=len(rows), lead=lead(rows, k), conditions=out)


def possible(y):
    """Whether one choice matches every path's best result."""
    matrix = np.asarray(y)
    return bool((matrix == matrix.max(axis=1, keepdims=True)).all(axis=0).any())


def probe_detail(r, k):
    samples = [r["paths"][p]["samples"][k] for p in PATHS]
    labels = list(samples[0]["probes"])
    assert all(list(t["probes"]) == labels for t in samples) and labels[0] == "keep"
    y = np.array([[z["powers"] for z in t["probes"].values()] for t in samples])
    motion = []
    for t in samples:
        paired = []
        for j in (1, 2):
            h = t["probes"]["keep"]["hits"]
            valid = len(h) > j and t["when"] < h[j][3] < r["deadline"]
            if valid:
                delta = [1000*(z["hits"][j][0]-h[j][0]) for z in t["probes"].values()
                         if len(z["hits"]) > j and t["when"] < z["hits"][j][3] < r["deadline"]]
                paired.append(max(abs(x) for x in delta))
            else:
                paired.append(None)
        motion.append(paired)
    return dict(seed=r["seed"], actions=labels, scores=y.tolist(), common=possible(y[:3]),
                gain=(y.max(axis=1)-y[:, 0]).tolist(),
                loss=(y[:, 0]-y.min(axis=1)).tolist(), speed=motion)


def distinguish(detail, predictions):
    """Even hindsight cannot select differently when the class is the same."""
    a = np.array(detail["scores"])[:3]
    labels = np.asarray(predictions)[:3]
    return not detail["common"] and all(possible(a[labels == i]) for i in set(labels))


def authority(rows, k, priors):
    details = [probe_detail(r, k) for r in rows]
    counts = np.array([len(t["actions"])-1 for t in details])
    raw = np.array([t["speed"] for t in details], float)
    separated = {}
    for case in REQUIRE:
        predicted = classify(values(rows, k, case), priors[k])
        separated[case] = [t["seed"] for t, q in zip(details, predicted, strict=True)
                           if distinguish(t, q)]
    return dict(details=details, alternatives=int(counts.sum()), no_probe=int((counts == 0).sum()),
                no_common=[t["seed"] for t in details if not t["common"]],
                separated=separated, eligible=np.isfinite(raw).sum(axis=0),
                ten=(raw >= 10.).sum(axis=0), gain=(np.array([t["gain"] for t in details]) > 0).sum(0),
                loss=(np.array([t["loss"] for t in details]) > 0).sum(0))


def summarize(archive):
    early = [r for r in archive if r["roster"] != "1884"]
    short = [r for r in archive if r["roster"] == "1884"]
    assert (len(early), len(short)) == (48, 24)
    def complete(rows, k):
        return [r for r in rows if k in r["paths"]["base"]["samples"]]
    priors = {k: calibration(complete(early, k), k) for k in HORIZONS}
    out = dict(priors=priors)
    for panel, subset in (("early", early), ("short", short)):
        out[panel] = dict(powers=powers(subset))
        for k in HORIZONS:
            rows = complete(subset, k)
            part = observers(rows, k, priors)
            if panel == "short":
                part["probes"] = authority(rows, k, priors)
            out[panel][k] = part
    final = out["short"]["5"]
    passes = {c: final["conditions"][c]["accuracy"] >= .65 and final["conditions"][c]["auc"] >= .80
              for c in REQUIRE}
    opportunity = set.intersection(*(set(a) for a in final["probes"]["separated"].values()))
    out["advance"] = dict(observation=passes, opportunity=sorted(opportunity),
                          proceed=all(passes.values()) and len(opportunity) >= 2)
    return json.loads(json.dumps(out, default=lambda x: x.tolist(), allow_nan=False))


def main():
    data = read(DATA)
    assert all(digest(Path(p)) == h for p, h in data["pins"].items())
    result = summarize(data["rows"])
    if SUMMARY.exists():
        assert json.loads(SUMMARY.read_bytes()) == result
    else:
        with SUMMARY.open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    print(result["advance"])


if __name__ == "__main__":
    main()
