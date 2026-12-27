"""CL1713. Read saved camera measurements only for forecasts. Truth confined to fit and grading."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path("artifacts/cl1713_exposure_shape")
VIEWS = ROOT / "views.json.gz"
RESULTS = ROOT / "results.json"
METHODS = ("center", "spread", "moments", "shape", "mirror", "old_wrist")
BASELINES = METHODS[:3]
TICK = 1 / 30


def gap(row):
    return None if row["mark"] is None else row["mark"].get("gap")


def cues(side):
    """Frames before this entry include the earlier, higher approach."""
    higher = None
    for i, row in enumerate(side):
        d = gap(row)
        if d is None:
            continue
        if d > 4.:
            higher = i
        if d < 3.6 and higher is not None:
            yield (higher, i)
            if i + 1 < len(side) and gap(side[i + 1]) is not None:
                yield (higher, i, i+1)
            return


def validate(rows):
    last = None
    for row in rows:
        if row["read"] < row["stamp"] or (last and (row["stamp"] <= last["stamp"]
                                                    or row["read"] < last["read"])):
            raise ValueError("Invalid camera record")
        last = row


def vector(side, wrist, indices, method):
    """One feature vector at the decision read. No times from a later batch."""
    if method not in METHODS:
        raise ValueError("Unknown method")
    origin = side[indices[-1]]["read"]
    x = []
    for i in indices:
        row = side[i]
        support = [w for w in wrist if w["read"] <= row["read"]]
        pos = -2 if method == "old_wrist" else -1
        hand = support[pos] if len(support) >= -pos else None
        x.append(gap(row))
        for r in (row, hand):
            if r and (r["read"] > origin or r["stamp"] > r["read"]):
                raise ValueError("Undelivered image")
            m = r and r["mark"]
            x.extend([float(m is not None), (origin - r["stamp"]) / TICK if m else 0.])
            x.extend([m[k] for k in ("x", "y", "scale")] if m else [0.] * 3)
            if method == "center":
                continue
            spread = m and m["spread"]
            x.extend([float(spread is not None), spread or 0.])
            if method == "spread":
                continue
            shape = m and m["shape"]
            x.append(float(shape is not None))
            mu, std, skew, diff, tails = shape if shape is not None else [0.] * 5
            x.extend((mu, std))
            if method != "moments":
                sign = -1 if method == "mirror" else 1
                x.extend((sign * skew, sign * diff, tails))
    return np.asarray(x, float)


def extract(side, wrist):
    validate(side)
    validate(wrist)
    return [dict(read=side[ids[-1]]["read"], stamp=side[ids[-1]]["stamp"],
                 vectors={m: vector(side, wrist, ids, m) for m in METHODS})
            for ids in cues(side)]


def ridge(x, y):
    """Fit a fixed linear predictor. Standardize fitted columns only on development rows."""
    a = np.asarray(x)
    center, avg = a.mean(axis=0), np.mean(y)
    scale = a.std(axis=0)
    scale[scale < 1.e-7] = 1.
    z = (a - center) / scale
    beta = np.linalg.solve(z.T @ z + 12 * np.eye(z.shape[1]), z.T @ (np.array(y)-avg))
    return lambda v: float(avg + ((v - center) / scale) @ beta)


def fit(train, step, method):
    rows = [(readings[step], truth) for readings, truth in train if len(readings) > step]
    active = [(r, t) for r, t in rows if t["deadline"] is not None]
    classifier = ridge([r["vectors"][method] for r, _ in rows],
                       [float(t["deadline"] is not None) for _, t in rows])
    timer = ridge([r["vectors"][method] for r, _ in active],
                  [t["deadline"] - r["read"] for r, t in active])
    return classifier, timer


def grade(readings, truth, step, models):
    out = {key: truth[key] for key in ("room", "offer", "scan", "coefficient")}
    active = truth["deadline"] is not None
    data = readings[step] if len(readings) > step else None
    out.update(active=active, available=data is not None, modes={})
    if data:
        out["read"] = data["read"]
        out["offset_ms"] = 1000 * (data["read"] - truth["contact"])
    out["lead_ms"] = (1000 * (truth["deadline"] - data["read"]) if data and active else None)
    for mode in METHODS:
        presence, lead, delta = None, None, None
        call = good = False
        if data:
            vector = data["vectors"][mode]
            model = models[mode if mode in BASELINES else "shape"]
            presence, lead = [m(vector) for m in model]
            call = presence >= .5 and lead >= .100
            if active:
                delta = lead * 1000 - out["lead_ms"]
                good = call and out["lead_ms"] >= 100 and abs(delta) <= TICK*1000
        out["modes"][mode] = dict(presence=presence, forecast_s=lead, error_ms=delta,
                                  call=call, good=good, false=call and not active)
    return out


def summary(rows):
    active = [r for r in rows if r["active"]]
    modes = {}
    for key in METHODS:
        errors = [abs(r["modes"][key]["error_ms"]) for r in active if r["available"]]
        roles = [r["modes"][key] for r in rows]
        modes[key] = dict(correct=sum(m["good"] for m in roles), false=sum(m["false"] for m in roles),
                          mae=mean(errors) if errors else None, calls=sum(m["call"] for m in roles),
                          rejected=sum(r["available"] and r["modes"][key]["presence"] < .5
                                       for r in active),
                          gained=sum(r["modes"]["shape"]["good"] and not r["modes"][key]["good"]
                                     for r in active),
                          displaced=sum(r["modes"][key]["good"] and not r["modes"]["shape"]["good"]
                                        for r in active))
    return dict(returns=len(active), sticks=len(rows)-len(active), modes=modes,
                readable=sum(r["available"] for r in active),
                readable_sticks=sum(r["available"] for r in rows if not r["active"]),
                opportunity=sum((r["lead_ms"] or 0) >= 100 for r in active))


def gate(rows):
    s = summary(rows)
    result = {}
    for key in BASELINES:
        own, other = s["modes"]["shape"], s["modes"][key]
        gains = Counter()
        for r in rows:
            gains[r["room"]] += int(r["modes"]["shape"]["good"]) - int(r["modes"][key]["good"])
        without_best = sum(gains.values()) - max(0, max(gains.values()))
        enough = 10 * sum(gains.values()) >= s["returns"] - other["correct"]
        result[key] = dict(after_omission=without_best, by_room=dict(gains),
                           passed=without_best > 0 and enough and own["false"] <= other["false"])
    return result


def score(records):
    train, test = [], []
    for film in records:
        observations = extract(film["side"], film["wrist"])
        dest = train if film["room"] < 10 else test
        dest.append((observations, film))
    if len(train) != 60 or len(test) != 48:
        raise ValueError("Unexpected coverage")
    report = {}
    for step, name in enumerate(("near", "next")):
        models = {m: fit(train, step, m) for m in METHODS[:4]}
        scored = [grade(obs, truth, step, models) for obs, truth in test]
        checks = gate(scored)
        report[name] = dict(summary=summary(scored), gate=checks,
                            passed=all(r["passed"] for r in checks.values()),
                            train_coverage=sum(len(o) > step for o, t in train),
                            first=summary([r for r in scored if not r["offer"]]),
                            second=summary([r for r in scored if r["offer"]]),
                            laws={str(c): summary([r for r in scored if r["coefficient"] == c])
                                  for c in (.49, .72)},
                            scans={str(c): summary([r for r in scored if r["scan"] == c])
                                   for c in (-.032, 0., .032)}, trials=scored)
    return report


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    source = json.loads(gzip.decompress(VIEWS.read_bytes()))
    for name, sha in source["pins"].items():
        path = (ROOT if name.endswith(".md") else Path(__file__).parent) / name
        if sha != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError("Changed input " + name)
    report = score(source["views"])
    report["files"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (Path(__file__), VIEWS)}
    text = json.dumps(report, allow_nan=False, indent=2) + "\n"
    if parser.parse_args().record:
        with RESULTS.open("x") as f:
            f.write(text)
    elif RESULTS.read_text() != text:
        raise ValueError("Different results")
    for k in ("near", "next"):
        print(k, report[k]["summary"], report[k]["gate"])


if __name__ == "__main__":
    main()
