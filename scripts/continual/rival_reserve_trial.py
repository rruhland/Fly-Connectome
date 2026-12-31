"""CL2006. Match every triggered incoming snapshot, grading both hits and misses."""
from pathlib import Path
import json
import sys

import numpy as np

from . import rival_center_pilot as pilot, rival_center_diagnostic as check
from . import rival_reserve_fit as fit, rival_reserve as arm, rival_confirm as confirmation
from .rival_center_pilot import history, native
from .rival_reserve_fit import ROOT

PRACTICE = ROOT/"development.json.gz"
LOCK = ROOT/"selection.json"
TRANSFER = ROOT/"transfer.json.gz"
EARLY = ("initial", "early", "fast")


def cases(transfer, files):
    if transfer:
        files.add(Path(confirmation.__file__))
        with confirmation.fixed():
            yield from history.witness.cases("settle", files)
    else:
        yield from history.cases(files)


def precursor(stance, limits, ref, last, n):
    step, lo, hi = limits
    controller = arm.Reserve(stance, limits, ref, last)
    rates = []
    for _ in range(n):
        u = controller.issue(ref)
        rates.append(u)
        ref = np.clip(ref+step*u, lo, hi)
    return np.array(rates), ref


def grade(court, state, actors):
    results = court.run(state, actors)
    actual = court.run(state, {k: native.fixed(np.asarray(v["tape"])) for k, v in results.items()})
    for k, record in results.items():
        native.equivalent(actual[k], record)
        record["guard"] = check.through_contact(court, state, record)
    return results


def process(court, models, start, state, p, t, m, roles):
    stance, old, fast = models
    at = m["start"]
    before = np.asarray(p["actions"][at:t])[:, :5]
    f = m["r"]["choice"]["f"]
    branch = m["trial"].get("branch", "wait")
    eligible = arm.late.enabled(f, branch)
    obs = p["obs"][t:t+46]
    baseline = pilot.baseline(p, t, m)
    actors = dict(stock=native.fixed(baseline))
    if eligible:
        actors["late"] = pilot.Issue(arm.drive(old, court.limits, f, p["obs"][t-1][2], "late"), obs)
    replay, fault, history0 = court.advance(start, state, before)
    assert not fault
    np.testing.assert_allclose(history0, [a[2][:5] for a in p["obs"][at:t+1]], rtol=0., atol=1.e-7)
    results = grade(court, state, actors)
    first = results["stock"]
    expected = first["grades"][0]
    assert (expected["hit"], expected["win"]) == pilot.legal(p, m)
    count = min(len(first["q"]), pilot.prefix(p, t, m))
    np.testing.assert_allclose(first["q"][:count], [o[2][:5] for o in obs[:count]], atol=1.e-7, rtol=0.)
    for row in results.values():
        row.update(pre=before.tolist(), poses=np.array(history0).tolist())
    if not eligible:
        results["late"] = results["stock"]
    proposal, terminal = precursor(stance, court.limits, np.asarray(p["obs"][at][3][:5]),
                                   p["actions"][at-1], len(before))
    changed, reason, q = court.advance(start, state, proposal)
    if reason:
        for role in roles:
            results[role] = dict(pre=proposal.tolist(), poses=np.array(q).tolist(),
                                 guard=dict(reason=reason), grades=[])
        return results
    np.testing.assert_allclose(changed["ref"][:5], terminal, atol=1.e-8, rtol=0.)
    if eligible:
        actors = {k: pilot.Issue(arm.drive(fast if k == "fast" else old, court.limits,
                                          f, q[-2], k), obs) for k in roles}
    else:
        # A parallel archived movement supplies only the current command.
        recover = arm.Rejoin(f, terminal, p["obs"][t][3], court.limits)
        def fallback(k, measured, ref):
            return recover.issue(k, ref, baseline[k]) if k < 46 else np.zeros(5)
        actors = {roles[0]: fallback}
    response = grade(court, changed, actors)
    for role in roles:
        record = response[role if eligible else roles[0]]
        record.update(pre=proposal.tolist(), poses=np.array(q).tolist())
        results[role] = record
    return results


def scores(results, role):
    r = results[role]
    if r["guard"]["reason"]:
        return 0, 0, 0
    g = r["grades"]
    return int(all(x["win"] for x in g)), int(g[0]["win"]), int(g[0]["hit"])


def rank(rows, role):
    candidate, base = [np.array([scores(r["results"], name) for r in rows]) for name in (role, "stock")]
    delta = candidate-base
    return [int(x) for x in (delta[:, 0].sum(), delta[:, 1].sum(), -(delta[:, 1] < 0).sum())]


def freeze():
    files = set()
    history0 = check.trial.checked(PRACTICE, files)
    ranks = {k: rank(history0["rows"], k) for k in EARLY}
    role = max(EARLY, key=ranks.get)
    with LOCK.open("x") as out:
        json.dump(dict(role=role, ranks=ranks, pins=native.pins(files), cpu=native.cpu()), out, indent=2)
        out.write("\n")
    print(role, ranks)


def selected(files):
    record = json.loads(LOCK.read_bytes())
    if native.pins(record["pins"]) != record["pins"]:
        raise ValueError("Development changed")
    files.update({LOCK, *map(Path, record["pins"])})
    return record["role"]


def run(transfer):
    files = pilot.sources() | {Path(x.__file__) for x in (arm, check, check.trial, fit)} | {Path(__file__)}
    roles = (selected(files),) if transfer else EARLY
    dest = TRANSFER if transfer else PRACTICE
    assert not dest.exists()
    stance, fast = fit.load(files)
    models = stance, pilot.weights.load(files)[1][1], fast
    rows, bypass = [], []
    with native.court(files) as court:
        for (_, start, state), p, t, m, _ in cases(transfer, files):
            if not m["j"]:
                continue
            at = m["start"]
            packet = p["obs"][at][1]
            hint = m["trial"]["guess"]
            branch = m["trial"].get("branch", "wait")
            f = m["r"]["choice"]["f"]
            row = dict(index=[m["i"], m["p"], m["j"]], packet=packet, hint=hint, f=f,
                       branch=branch, eligible=arm.late.enabled(f, branch), original=pilot.legal(p, m))
            if not arm.warning(packet, hint):
                bypass.append(row)
                continue
            row["results"] = process(court, models, start, state, p, t, m, roles)
            rows.append(row)
            print(row["index"], branch, row["eligible"], {k: scores(row["results"], k)
                  for k in row["results"]}, native.cpu(), flush=True)
        print(len(rows), len(bypass), court.checks, flush=True)
    native.store(dest, files, rows=rows, bypass=bypass, checks=court.checks, roles=roles)


if __name__ == "__main__":
    sys.setrecursionlimit(7700)
    if sys.argv[1] == "freeze":
        freeze()
    elif sys.argv[1] in ("development", "transfer"):
        run(sys.argv[1] == "transfer")
    else:
        raise ValueError(sys.argv)
