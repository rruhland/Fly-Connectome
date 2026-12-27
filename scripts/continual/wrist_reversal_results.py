"""CL1828. Offline paired statistics, without simulator or camera dependencies."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

ROOT = Path("artifacts/cl1828_wrist_reversal")
SOURCE = ROOT/"screen.json.gz"


def scores(rows, role, ref="old"):
    cases = [r["motion"][role] for r in rows]
    y = np.array([r["n"] for r in cases])
    x = np.array([r["motion"][ref]["n"] for r in rows])
    d = y-x
    groups = sorted({(r["panel"], r["group"]) for r in rows})
    delta = [int(d[[(r["panel"], r["group"]) == g for r in rows]].sum()) for g in groups]
    result = dict(count=len(rows), scores=y, through=[int((y >= k).sum()) for k in (1, 2, 3, 4, 8)],
                  gains=int(d.clip(min=0).sum()), losses=int((-d).clip(min=0).sum()),
                  displaced=int(((y == 0) & (x > 0)).sum()), median=np.median(y),
                  omit=int(d.sum()-max(delta)), delta=delta,
                  **{k:sum(r[k] for r in cases) for k in ("n", "high", "floor", "strong")})
    if role != "active_landing":
        result.update(measured=sum(r["measured"] for r in cases), issued=sum(r["issued"] for r in cases),
                      changed=sum(r["changed"] for r in cases), tail=max(r["tail"] for r in cases))
    return result


def matching(row, d):
    actions = row["motion"]
    extremal = [actions[k]["wrist"] for k in ("old", f"shift{d}", f"wait{d}")]
    return row["active"] and extremal[0] == extremal[1] == extremal[2]


def contact(rows, roles):
    out = []
    for j in (0, 1):
        common = [r for r in rows if all(r["motion"][role]["contacts"][j] for role in roles)]
        data = dict(n=len(common))
        if common:
            for role in roles:
                values = np.array([r["motion"][role]["contacts"][j] for r in common])*1000.
                data[role] = dict(speed=values[:, 0].mean(), rise=values[:, 1].mean(),
                                  time=values[:, 3].mean(), good=int((values[:, 1] >= 45).sum()))
        out.append(data)
    return out


def contrast(rows, d):
    batch = [r for r in rows if matching(r, d)]
    same = [r for r in batch if r["release"] is not None]
    roles = ("old", f"shift{d}", f"wait{d}")
    out = {}
    for label, subset in (("all", rows), ("equal", batch), ("release", same)):
        if not subset:
            continue
        stats = {}
        for k in roles:
            motion = [r["motion"][k] for r in subset]
            stats[k] = dict(scores(subset, k), **{v:np.mean([r[v] for r in motion])
                                                  for v in ("bottom", "path", "travel", "lower")})
        out[label] = dict(roles=stats, encounters=contact(subset, roles), seeds=[r["seed"] for r in subset])
    return out


def summarize(rows):
    roles = list(rows[0]["motion"])
    parts = dict(all=rows, original=[r for r in rows if r["panel"] == "original"],
                 varied=[r for r in rows if r["panel"] == "varied"])
    totals = {k:{role:scores(part, role) for role in roles} for k, part in parts.items()}
    v = totals["all"]
    full, old, landing = (v[k] for k in ("full", "old", "active_landing"))
    advance = (full["n"] >= old["n"]+3 and full["n"] >= landing["n"]-1 and
               full["through"][0] >= landing["through"][0])
    return dict(stats=totals, vs_landing=scores(rows, "full", "active_landing"),
                timing={str(d):contrast(rows, d) for d in (2, 4)},
                clocks=contact(rows, ("old", "wrist", "other", "full", "landing")), advance=advance)


def main():
    start = process_time()
    data = json.loads(gzip.decompress(SOURCE.read_bytes()))
    assert all(sha256(Path(k).read_bytes()).hexdigest() == v for k, v in data["pins"].items())
    files = (SOURCE, Path(__file__))
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files}
    with (ROOT/"results.json").open("x") as f:
        json.dump(dict(summarize(data["rows"]), pins=pins, cpu=process_time()-start), f,
                  allow_nan=False, default=lambda x:x.tolist())
        f.write("\n")


if __name__ == "__main__":
    main()
