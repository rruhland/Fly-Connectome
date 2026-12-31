"""CL2068. Local award, retention, exposure and optical summaries without simulation."""
from pathlib import Path
import gzip
import json
import numpy as np

from . import rival_rise68 as actor

ROOT = Path("artifacts/cl2068_rival_rise")


def read(name):
    return json.loads(gzip.decompress((ROOT/name).read_bytes()))


def output(r, role):
    return r["results"][r["roles"][role]]


def preserved(r):
    a, b = [output(r, role) for role in ("stock", "confirm")]
    return bool(np.array_equal(a["tape"], b["tape"]))


def quality(q, tape):
    measured = np.diff(np.asarray(q), axis=0)*60.
    requested = np.asarray(tape)*5.2
    result = []
    for motion in (measured, requested):
        speed = np.sqrt(np.mean(motion**2))
        jerk = np.sqrt(np.mean(np.diff(motion, n=2, axis=0)**2))*3600.
        rapid = np.sum((motion[:-1]*motion[1:] < 0.) & (np.minimum(abs(motion[:-1]), abs(motion[1:])) > .3))
        result += [speed, jerk/max(1.e-12, speed), rapid*60./len(motion)]
    return result


def awards(rows):
    scores = {}
    for role in actor.ROLES:
        masks = np.array([[g["win"] for g in output(r, role)["grades"]] for r in rows], bool)
        if role == "stock":
            baseline = masks
        def ids(x):
            return [r["index"] for r, ok in zip(rows, x, strict=True) if ok]
        scores[role] = dict(wins=masks.sum(0).tolist(), stable=int(masks.all(1).sum()),
                            gains=ids(masks[:, 0] & ~baseline[:, 0]),
                            lost=ids(~masks[:, 0] & baseline[:, 0]),
                            displaced_stable=ids(~masks.all(1) & baseline.all(1)),
                            shifted_loss=(~masks & baseline).sum(0).tolist())
    return scores


def report(panel):
    rows = panel["rows"]
    changed = [r for r in rows if not preserved(r)]
    subset = [r for r in panel["optical"] if r["high"]]
    def mae(samples):
        if not samples:
            return {}
        return {role: float(np.mean([abs(r["target"]-r["predicted"].get(role, 0.)) for r in samples]))
                for role in ("raw", "warm", "frozen", "cold", "reset")}
    law = ("stock", "confirm")
    motion = {}
    for role in law:
        items = []
        for r in rows:
            y = output(r, role)
            n = min(r["n"], *(len(output(r, k)["q"]) for k in law))
            assert n > 3
            assert max(abs(np.ravel(y["tape"]))) <= .8
            items.append(quality(y["q"][:n], y["tape"][:n]))
        checks = [output(r, role)["clearance"] for r in rows]
        motion[role] = dict(means=np.mean(items, axis=0).tolist(),
                            changed=np.mean([v for r, v in zip(rows, items, strict=True)
                                             if not preserved(r)], axis=0).tolist() if changed else None,
                            samples=sum(x["samples"] for x in checks),
                            nearest_mm=1000*min(x["minimum"] for x in checks),
                            negative=sum(x["negative"] for x in checks),
                            truncated=sum(x["truncated"] for x in checks))
    return dict(n=len(rows), changed=[r["index"] for r in changed], grades=awards(rows),
                by_branch={k: awards([r for r in rows if r["branch"] == k])
                           for k in actor.HIGH if any(r["branch"] == k for r in rows)},
                motion=motion, optical=dict(labels=len(panel["optical"]), high=len(subset),
                    mae=mae(panel["optical"]), high_mae=mae(subset), first5=mae(subset[:5])))


def gate(groups, required=(3, 2)):
    net = robust = 0
    good = True
    for g in groups.values():
        a, b = (g["grades"][k] for k in ("stock", "confirm"))
        net += b["wins"][0]-a["wins"][0]
        robust += b["stable"]-a["stable"]
        m, n = (g["motion"][k] for k in ("stock", "confirm"))
        good &= not b["lost"] and not n["negative"] and n["means"][1] <= 1.05*m["means"][1]
    return dict(net=net, stable=robust, passed=good and net >= required[0] and robust >= required[1])


if __name__ == "__main__":
    data = read("trials.json.gz")
    scores = {name: report(panel) for name, panel in data["panels"].items()}
    print(gate(scores))
    for k, v in scores.items():
        print(k, len(v["changed"]), v["grades"]["confirm"], v["motion"])
