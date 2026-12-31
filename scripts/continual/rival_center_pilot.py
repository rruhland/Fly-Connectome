"""CL2004. Verify all earlier waits and withdrawals and grade late motions."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from . import rival_settle as history, rival_center as policy, rally_extension_court as native
from . import rally_canopy_live as weights

ROOT = Path("artifacts/cl2004_rival_center")
PLAN = ROOT/"PROTOCOL.md"
LOCK = "a4266621052ab619823f13afda1e70aab579c078c1711db4df20d48c090bc950"
TRIAL = ROOT/"pilot.json.gz"


def prefix(p, t, meta):
    req = meta["r"]
    n = min(46, len(p["obs"])-t, req.get("recovery", req["tick"]+46)-req["tick"])
    hit = p["placements"]["delivered"][meta["j"]]["near_contact"]
    if hit:
        n = min(n, hit["step"]-t)
    assert n > 0
    return n


def baseline(p, t, meta):
    n = prefix(p, t, meta)
    tape = np.zeros((46, 5))
    tape[:n] = np.asarray(p["actions"][t:t+n])[:, :5]
    return tape


class Issue:
    def __init__(self, drive, obs):
        self.drive, self.obs = drive, obs

    def __call__(self, k, q, ref):
        packet = self.obs[k][1] if k < len(self.obs) else None
        return self.drive.issue(k, q, ref, packet)


def legal(p, m):
    delivered = p["placements"]["delivered"][m["j"]]
    return bool(delivered["near_contact"]), bool(delivered["near_landed"])


def summarize(results):
    rows = {}
    for r in results:
        for label, data in r["results"].items():
            record = rows.setdefault(label, dict(n=0, hit=0, legal=0, stable=0))
            record["n"] += 1
            record["hit"] += int(data["grades"][0]["hit"])
            record["legal"] += int(data["grades"][0]["win"])
            record["stable"] += int(all(g["win"] for g in data["grades"]))
    return rows


def sources():
    files = {PLAN, Path(__file__), Path(policy.__file__), Path(history.__file__),
             Path(history.witness.__file__), Path(weights.__file__),
             Path(policy.brake.__file__), Path(policy.rear.__file__),
             *[Path(f.__code__.co_filename) for f in
               (policy.rear.code, policy.rear.renewed, policy.rear.ramp)]}
    if not __debug__ or sha256(PLAN.read_bytes()).hexdigest() != LOCK:
        raise RuntimeError("Use original protocol with assertions")
    return files


def check(court, state, results, p, t, m):
    plain = court.run(state, {name: native.fixed(np.array(row["tape"])) for name, row in results.items()})
    for name, row in results.items():
        native.equivalent(plain[name], row)
    grade = results["stock"]["grades"][0]
    if (grade["hit"], grade["win"]) != legal(p, m):
        raise ValueError((m["i"], m["j"], grade, legal(p, m)))
    angles = results["stock"]["q"]
    count = min(len(angles), prefix(p, t, m))
    np.testing.assert_allclose(np.asarray(angles)[:count, :5],
                               [o[2][:5] for o in p["obs"][t:t+count]], atol=1e-7, rtol=0.)


def run():
    files = sources()
    bank = weights.load(files)[1][1]
    records = []
    with native.court(files) as court:
        for (_, _, state), p, t, m, _ in history.cases(files):
            if not m["j"]:
                continue
            label = m["trial"].get("branch", "wait")
            if label not in ("wait", "rejoin"):
                continue
            f = m["r"]["choice"]["f"]
            actors = dict(stock=native.fixed(baseline(p, t, m)))
            if policy.enabled(f, label):
                for mode in ("rear", "brake", "linear"):
                    for revise in (False, True):
                        name = mode+("_renew" if revise else "")
                        drive = policy.Drive(bank, court.limits, f, p["obs"][t-1][2], mode, revise)
                        actors[name] = Issue(drive, p["obs"][t:t+46])
            results = court.run(state, actors)
            check(court, state, results, p, t, m)
            index = [m["i"], m["p"], m["j"]]
            revisions = {k: a.drive.revision for k, a in actors.items() if k != "stock"}
            records.append(dict(index=index, branch=label, f=f, results=results, revisions=revisions))
            if revisions:
                print(index, {k: [int(g["hit"])+int(g["win"]) for g in r["grades"]]
                              for k, r in results.items()}, flush=True)
        assert len(records) == 66 and sum(len(r["results"]) > 1 for r in records) == 7
        summary = summarize(records)
        print(summary, court.checks, native.cpu(), flush=True)
    native.store(TRIAL, files, rows=records, counts=summary, checks=court.checks)


if __name__ == "__main__":
    sys.setrecursionlimit(7700)
    run()
