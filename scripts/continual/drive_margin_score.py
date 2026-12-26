"""CL1516. Score active reissues and held-command sensitivity, simulator-free."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .drive_margin import ROOT

FINE = ("8", "16")


def close(r):
    return r["drive"] > 0 and abs(r["loft"]) < .5 and r["forward"] >= .05


def channel(s):
    return s["proxy"][1], s["packet"][1]


def grade(r):
    a, b = r["base"], r["drive"]
    public = None
    if a["public"] is not None and b["public"] is not None:
        x, y = np.subtract(channel(b["public"]), channel(a["public"]))
        public = dict(proxy=float(x), packet=float(y))
    runs = {}
    for k in ("1", *FINE):
        if k not in a["runs"] or k not in b["runs"]:
            continue
        original, correction = a["runs"][k], b["runs"][k]
        v = np.subtract(correction["exit"], original["exit"])
        u, w = original["first"], correction["first"]
        runs[k] = dict(forward=float(v[1]), up=float(v[2]), drive=w["drive"]-u["drive"],
                       depth=w["depth_mm"]-u["depth_mm"], loft=w["loft_deg"]-u["loft_deg"],
                       projected=[arm["runs"][k]["projection"]["far"] for arm in (a, b)])
    verified = all(k in runs for k in FINE)
    strong = 0
    if verified:
        for sign in (-1, 1):
            if all(sign*runs[k]["forward"] >= .05 for k in FINE):
                strong = sign
    return dict(game=r["game"], id=r["id"], height=r["height"], legal=[a["legal"], b["legal"]],
                verified=verified, feasible=all(k in runs and close(runs[k]) for k in FINE),
                strong=strong, public=public, **runs)


def signs(group):
    out = dict(positive=sum(all(g[k]["forward"] > 0 for k in FINE) for g in group),
               negative=sum(all(g[k]["forward"] < 0 for k in FINE) for g in group))
    for metric in ("packet", "proxy"):
        found = [g for g in group if g["public"] is not None]
        good = [g for g in found if all(g["public"][metric]*g[k]["forward"] > 0 for k in FINE)]
        launches = {g["id"] for g in group}
        out[metric] = dict(eligible=len(group), observed=len(found), correct=len(good),
                           launches=len(launches), passes=len(launches) >= 4 and len(good)*4 >= 3*len(group))
    return out


def stats(group, rows):
    wins = [g["legal"] for g in group]
    selected = {(g["id"], g["height"]) for g in group}
    body = [r for r in rows if (r["id"], r["height"]) in selected]
    motion = {source:{k:[float(np.mean([r[a][source][k] for r in body])) for a in ("base", "drive")]
                      for k in ("travel", "turns", "jerk_speed", "speed")}
              for source in ("issued", "measured")}
    return dict(n=len(group), won=np.sum(wins, axis=0).tolist(),
                saves=[g["id"] for g in group if g["legal"] == [False, True]],
                losses=[g["id"] for g in group if g["legal"] == [True, False]],
                verified=sum(g["verified"] for g in group), feasible=sum(g["feasible"] for g in group),
                motion=motion)


def summarize(rows):
    actual = {(r["game"], r["height"]) for r in rows}
    expected = {(i, h) for i in range(12) for h in ((0., -.001, .001) if 3 <= i < 9 else (0.,))}
    assert len(rows) == len(actual) and actual == expected
    records = [grade(r) for r in rows]
    weak = [g for g in records if 3 <= g["game"] < 9]
    stock = [g for g in records if not 3 <= g["game"] < 9]
    all_heights = [[g for g in weak if g["game"] == i] for i in range(3, 9)]
    stable = [g[0]["id"] for g in all_heights if all(r["legal"] == [False, True] for r in g)]
    feasible = [g[0]["id"] for g in all_heights if all(r["feasible"] for r in g)]
    strong = [r for r in records if r["strong"]]
    other = [r for r in records if r["verified"] and not r["strong"]]
    return dict(weaker=stats([w for w in weak if w["height"] == 0.], rows), stock=stats(stock, rows),
                all_weaker=stats(weak, rows), stable=stable, feasible_all=feasible,
                strong=signs(strong), small_or_disagree=signs(other),
                strong_nominal=signs([g for g in strong if not g["height"]]),
                records=records)


def read():
    data = json.loads((ROOT/"results.json").read_text())
    for p, digest in data["pins"].items():
        assert sha256(Path(p).read_bytes()).hexdigest() == digest, p
    return summarize(data["rows"])


if __name__ == "__main__":
    print(json.dumps(read(), indent=2, allow_nan=False))
