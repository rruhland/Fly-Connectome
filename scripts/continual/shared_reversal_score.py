"""CL1895. Summarize matched movement, controls, exposure and held travel."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .shared_reversal_replay import DATA, ROOT, ROLES, read

RESULT = ROOT/"summary.json"


def difference(rows, key, other):
    a, b = [np.array([row[k]["n"] for row in rows]) for k in (key, other)]
    delta = a-b
    groups = delta.reshape(6, -1).sum(1)
    return dict(net=delta.sum(), gained=delta.clip(min=0).sum(), lost=-delta.clip(max=0).sum(),
                omit=delta.sum()-groups.max(), groups=groups,
                saved=[((a >= n) & (b < n)).sum() for n in (1, 2, 4)],
                displaced=[((a < n) & (b >= n)).sum() for n in (1, 2, 4)],
                changed={str(row["seed"]): v for row, v in zip(rows, delta, strict=True) if v})


def motion(values, signal):
    relevant = [v for v in values if v[signal]["axes"]["arm"]["jerk_per_speed"] is not None]
    stats = {field: np.average([v[signal]["axes"]["arm"][field] for v in relevant],
                              weights=[v["length"]-1 for v in relevant])
             for field in ("speed", "jerk", "jerk_per_speed")}
    return dict(stats, rapid=sum(v[signal]["rapid"] for v in values),
                turns=sum(v[signal]["axes"]["arm"]["reversals"] for v in values))


def statistics(rows, key):
    records = [r[key] for r in rows]
    measures = [t["motion"] for t in records if t["motion"]]
    full = [t["complete"] for t in records if t["complete"] is not None]
    earlier = [x["tail"] for x in measures if x["tail_frames"] == 15]
    def mean(seq):
        return [len(seq), np.mean(seq) if seq else None]
    n = np.array([t["n"] for t in records])
    return dict(offers=len(rows), active=len(measures), median=np.median(n),
                reach=(n[:, None] >= np.arange(1, 9)).sum(0),
                **{field: sum(t[field] for t in records) for field in
                   ("n", "floor", "high", "strong", "before_issue", "before_move")},
                triggered=sum(np.any(t["weights"]) for t in records),
                changed=sum(t["first"] is not None for t in records),
                tail=mean(full), recorded_tail=mean(earlier),
                issued=motion(measures, "issued"), measured=motion(measures, "measured"),
                comparison={b: difference(rows, key, b) for b in ("base", "clock", "fixed", "camera", "late")})


def gate(panel, primary):
    a, b = panel["camera"], panel["base"]
    x, y = a["measured"], b["measured"]
    parts = dict(no_fewer=a["n"] >= b["n"] and a["reach"][1] >= b["reach"][1],
                 speed=.95 <= x["speed"]/y["speed"] <= 1.05,
                 rapid=x["rapid"] <= y["rapid"], jerk=x["jerk_per_speed"] <= y["jerk_per_speed"],
                 travel=a["tail"][1] <= b["tail"][1])
    if primary:
        parts.update(score=all(a["comparison"][name]["omit"] > 0 for name in ("base", "clock", "fixed")),
                     retained=not any(a["comparison"]["base"]["displaced"]),
                     timing=a["floor"] >= b["floor"] and a["strong"] >= b["strong"])
    return dict(parts, advance=all(parts.values()))


def summarize(data):
    panels = {name: {k: statistics(rows, k) for k in ROLES} for name, rows in data["rows"].items()}
    check = {name: gate(x, name == "varied") for name, x in panels.items() if name != "development"}
    return json.loads(json.dumps(dict(panels=panels, checks=check, advance=all(v["advance"] for v in check.values())),
                                 default=lambda x:x.tolist(), allow_nan=False))


def main():
    raw = read(DATA)
    assert all(sha256(Path(p).read_bytes()).hexdigest() == h for p, h in raw["pins"].items())
    score = summarize(raw)
    if RESULT.exists():
        assert score == json.loads(RESULT.read_bytes())
    else:
        with RESULT.open("x") as f:
            json.dump(score, f, indent=2)
            f.write("\n")
    for panel, rows in score["panels"].items():
        print(panel)
        for k, r in rows.items():
            m, d = r["measured"], r["comparison"]["base"]
            print(k, r["n"], r["reach"][:4], [r["floor"],r["high"],r["strong"]],
                  [d["gained"],d["lost"],d["omit"]], [r["changed"],r["before_issue"],r["before_move"]],
                  [m["rapid"],r["issued"]["rapid"]], *[round(v, 3) for v in
                    (m["speed"],m["jerk_per_speed"],r["tail"][1])])
    print(score["checks"])


if __name__ == "__main__":
    main()
