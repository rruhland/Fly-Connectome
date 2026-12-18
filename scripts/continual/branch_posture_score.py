"""CL443. Grade clearance, delivery, stability and contact depth separately."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from statistics import median

import numpy as np

from .branch_posture import ROLES, ROOT


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def grade(v):
    base = v["nominal"]
    runs = [base, *v["shifts"]]
    for r in runs:
        valid = r["paid"] and all(r["same"]) and not r["blocked"]
        assert r["valid"] == valid
        assert not valid or r["hit"] is not None
        assert np.max(np.abs(r["actions"])) <= .8
        n = min(len(r["actions"]), len(base["actions"]))
        assert r["actions"][:n] == base["actions"][:n]
    assert [x["dz"] for x in runs] == ([0., -.001, .001] if base["valid"] else [0.])
    return dict(legal=base["valid"], stable=all(r["valid"] for r in runs),
                hit=bool(base["hit"]), depth=base["hit"]["ball"][1] if base["hit"] else None,
                clearance=any(r["blocked"] for r in runs),
                changed=any(not all(r["same"]) for r in runs), count=len(runs))


def summary(rows, role):
    low = [r for r in rows if not r["prior"]]
    prior = [r for r in rows if r["prior"]]

    def group(data):
        results = [r["actions"][role] for r in data]
        depths = [v["depth"] for v in results if v["hit"]]
        return dict(n=len(data), depth=median(depths) if depths else None,
                    **{k: sum(r[k] for r in results)
                       for k in ("hit", "legal", "stable", "clearance", "changed", "count")})

    ids = sorted({r["key"][1] for r in low if r["actions"][role]["stable"]})
    return dict(low=group(low), prior=group(prior), all=group(rows), stable_launches=ids)


def report():
    files = {Path(__file__), ROOT/"PROTOCOL.md"}
    rows = []
    cpu = 0.
    for slot in range(2):
        path = ROOT/f"part-{slot}.json.gz"
        files.add(path)
        with gzip.open(path) as f:
            raw = json.load(f)
        assert all(digest(k) == v for k, v in raw["pins"].items())
        cpu += raw["cpu"]
        for r in raw["rows"]:
            trials = r["trials"]
            assert set(trials) == set(ROLES)
            n = r["receipt"] - r["start"]
            shared = trials["common"]["nominal"]["actions"][:n]
            for role in ROLES[1:]:
                assert trials[role]["nominal"]["actions"][:n] == shared
            out = {k: grade(v) for k, v in trials.items()}
            assert out["original"]["legal"] == r["prior"] and not out["common"]["legal"]
            assert r["prior"] != r["bits"][1]
            rows.append(dict(key=r["key"], prior=r["prior"], bits=r["bits"],
                             window=r["first"]-r["receipt"], actions=out))
    assert len({tuple(r["key"]) for r in rows}) == len(rows) == 12
    assert sum(r["prior"] for r in rows) == 6
    stats = {k: summary(rows, k) for k in ROLES}
    a, b = stats["three"], stats["one"]
    passed = (len(a["stable_launches"]) >= 3 and a["prior"]["legal"] >= 5
              and a["all"]["legal"] > b["all"]["legal"] and not a["all"]["clearance"])
    pins = {str(f.resolve().relative_to(Path.cwd())): digest(f) for f in files}
    return dict(rows=rows, stats=stats, passed=passed, cpu=cpu, pins=pins)


if __name__ == "__main__":
    d = report()
    (ROOT/"results.json").write_text(json.dumps(d, separators=(",", ":"), allow_nan=False)+"\n")
    print(d["passed"], d["cpu"])
    for k, v in d["stats"].items():
        print(k, v)
