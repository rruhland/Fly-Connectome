"""CL1585. Exchange just the first differing forecast in a bounded pitch response."""
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from . import lead_credit as credit
from .reference_lead import Movement, Memory, bounded

ROOT = Path("artifacts/cl1585_lead_exchange")
PINS = {ROOT / "PROTOCOL.md": "cee04f83e3cd34b5c93be26964661be104c7a42847bd2fd809b80ccc7526f05c",
        credit.ROOT / "results.json.gz": "bfd9278b2fb6d2eda2ce792e8525bdfce5796cea7038f5aecb4b81a3d944a881"}
PAIRS = dict(lead=("carry", "direct"), table=("carry", "cold"), previous=("previous", "within"))
SEQUENCE = ("a", "b", "a_with_b", "b_with_a")
STRESSES = ("original", "reverse", "mixed", "mixed_reverse")
PITCH = credit.PITCH


def stresses(row):
    for amount in (0., .2):
        for disturbance in (1, -1):
            p = np.array(row["params"], float)
            p[31:58] += amount * (np.array(row["original"]) - p[31:58])
            p[106] *= disturbance
            yield p


def sent(origin, targets, predictions, limits):
    """Recompute all future bounds following even a single changed forecast."""
    u = v = np.zeros(3)
    commands = []
    for goal, prediction, cap in zip(targets, predictions, limits, strict=True):
        v = bounded(goal - origin + prediction - u, u, v, origin, cap)
        u = u + v
        commands.append(origin + u)
    return np.array(commands)


def exchange(origin, targets, caps, predictions, left, right):
    source = [predictions[left], predictions[right]]
    original = [sent(origin, targets, f, caps) for f in source]
    indices = credit.difference(*original)
    if not indices:
        return None, original + original
    i = indices[0]
    a, b = [p.copy() for p in source]
    a[i], b[i] = b[i].copy(), a[i].copy()
    changed = [sent(origin, targets, f, caps) for f in (a, b)]
    for src, x in zip(reversed(original), changed, strict=True):
        np.testing.assert_array_equal(src[:i+1], x[:i+1])
    return i, original + changed


def contrast(prior, run, r, original, u, origin, caps, predictions, renewal, pair):
    a, b = r["start"], r["stop"]
    i, commands = exchange(origin, u[a:b, PITCH], caps, predictions, *pair)
    applied = [credit.transport(x, origin, 1, caps) for x in commands]
    for j, role in enumerate(pair):
        np.testing.assert_array_equal(commands[j], original["sent"][role]["commands"])
        if i is not None:
            np.testing.assert_array_equal(applied[j][:i+2], applied[3-j][:i+2])
    diff = credit.difference(*applied[:2])
    paths = np.array([credit.padded(u, x, a, b) for x in applied])
    params = list(stresses(r))
    grades = []
    for p in params:
        h = run(p, paths)
        deadline = (b+p[107])/30
        counts = prior.contact_budget.counts(h[None], deadline)[0]
        visible = [c[(c[:, 3] > 0) & (c[:, 3] < deadline)] for c in h]
        if not grades:
            for j, role in enumerate(pair):
                old = original["delay"]["1"][role]
                assert old["hits"] == counts[j]
                np.testing.assert_allclose(visible[j], old["contacts"], atol=1e-7, rtol=0)
            ordinary = [len(c) for c in visible]
            nominal = [c[:, :4].tolist() for c in visible]
        grades.append(counts.tolist())
    def movement(tape, track):
        return credit.stats(prior.paired_lift.motion(params[0], tape, a, b)[track])
    motion = dict(measured=[movement(tape, "measured") for tape in paths],
                  issued=[movement(credit.padded(u, c, a, b), "issued") for c in commands])
    detail = None
    if i is not None:
        detail = dict(target=u[a+i, PITCH].tolist(),
                      forecast=[predictions[t][i].tolist() for t in pair],
                      sent=[x[i].astype(int).tolist() for x in commands[:2]],
                      next=u[a+i+1, PITCH].tolist() if a+i+1 < b else None)
    return dict(first=i, applied=diff[0] if diff else None, before=i is not None and a+i < renewal,
                detail=detail, hits=grades, ordinary=ordinary, nominal=nominal, motion=motion)


def assess(h):
    """A two-way exchange requires both branches to take the opposite count."""
    a, b, x, y = np.asarray(h).T
    swap = (a != b) & (x == b) & (y == a)
    return np.array([a-b, y-b, a-x, swap], int).T


def summarize(rows, pair):
    data = [r["contrasts"][pair] for r in rows]
    h = np.array([x["hits"] for x in data])
    tests = np.array([assess(v) for v in h])
    delta = tests[:, :, 0]
    motion = {src:[credit.aggregate([r["motion"][src][i] for r in data]) for i in range(4)]
              for src in ("issued", "measured")}
    def seeds(mask):
        return [rows[j]["seed"] for j in np.flatnonzero(mask)]
    results = dict(offers=len(data), changed=sum(r["first"] is not None for r in data),
                   applied=sum(r["applied"] is not None for r in data),
                   before=sum(r["before"] for r in data), motion=motion,
                   totals=h.sum(0).tolist(), ordinary=np.sum([r["ordinary"] for r in data], 0).tolist(),
                   first=h[::len(rows)//4, 0].sum(0).tolist(),
                   runs=[(h[:, 0] >= k).sum(0).tolist() for k in (1, 2, 3, 4, 8)])
    for key, sign in (("gain", 1), ("loss", -1)):
        condition = (delta * sign > 0)
        swapped = condition & (tests[:, :, 3] == 1)
        results[key] = dict(split=[seeds(cond) for cond in condition.T],
                            swapped=[seeds(cond) for cond in swapped.T],
                            stable=seeds(condition.all(1)), stable_swap=seeds(swapped.all(1)))
    return results


def criteria(summary, pair):
    groups = [s[pair] for s in summary.values()]
    winners = [s["gain"]["stable_swap"] for s in groups if s["gain"]["stable_swap"]]
    return len(winners) >= 2 and len(set(sum(winners, []))) > 1 and not any(
        s["loss"]["stable_swap"] for s in groups)


def main(output=ROOT/"results.json.gz"):
    from . import relative_inverse_score as prior
    for path, pin in PINS.items():
        assert sha256(path.read_bytes()).hexdigest() == pin
    old = json.loads(gzip.decompress((credit.ROOT/"results.json.gz").read_bytes()))
    files = [*PINS, Path(__file__), Path("tests/test_lead_exchange.py")]
    for path, digest in old["pins"].items():
        assert sha256(Path(path).read_bytes()).hexdigest() == digest
        files.append(Path(path))
    donor = Memory()
    for game in prior.requests(prior.DONOR)[0]:
        for _, _, tape in game:
            credit.add_completed(donor, tape, 0, prior.N)
    cases = json.loads(prior.source.PREFIX.read_text())["panels"]
    cases["CL1519"] = json.loads(prior.third.PREFIX.read_text())
    base = json.loads(prior.pitch.BASE.read_text())
    follow = json.loads(prior.pitch.FOLLOW.read_text())["w"]
    rows = {}
    with prior.pitch.fork.runtime() as run:
        for panel in credit.PANELS:
            rows[panel] = []
            loc = ("cl1519_preload_play/base" if panel == "CL1519"
                   else panel.lower()+"_release_learning/online")
            for group in range(4):
                live = json.loads(gzip.decompress((ROOT.parent/f"{loc}-{group}.json.gz").read_bytes()))
                body = live[0]["local_body"]
                keep = dict(carry=deepcopy(donor), cold=Memory())
                prev = deepcopy(donor)
                selected = [r for r in cases[panel]["rows"] if r["group"] == group]
                for log, r in zip(live[:-1], selected, strict=True):
                    original = old["rows"][panel][len(rows[panel])]
                    assert r["seed"] == log["seed"] == original["seed"]
                    a, b = r["start"], r["stop"]
                    u, origin, caps = prior.camera_requests(log, a, b, body, base, follow)
                    models = dict(**keep, previous=prev, within=deepcopy(donor))
                    forecasts = {"direct": np.zeros((b-a, 3))}
                    for key, bank in models.items():
                        learner = Movement(bank, origin)
                        forecasts[key] = np.array([learner.receive(goal) for goal in u[a:b, PITCH]])
                    prev = deepcopy(donor)
                    credit.add_completed(prev, u, a, b)
                    renewal = next((j for j, t in enumerate(log["trace"][16:b+16])
                                    if t.get("renewed")), b)
                    contrasts = {k: contrast(prior, run, r, original, u, origin, caps, forecasts, renewal, pair)
                                 for k, pair in PAIRS.items()}
                    rows[panel].append(dict(seed=r["seed"], group=group, offer=r["offer"],
                        renewal=renewal-a if renewal < b else None, contrasts=contrasts))
            print(panel, prior.sim.cpu_time(), flush=True)
    summary = {panel:{k:summarize(seq, k) for k in PAIRS} for panel, seq in rows.items()}
    passed = {k:criteria(summary, k) for k in PAIRS}
    report = dict(pins=prior.source.pins(files), stresses=STRESSES, roles=SEQUENCE, pairs=PAIRS, rows=rows,
                  summary=summary, stable_two_way=passed, cpu=prior.sim.cpu_time())
    with output.open("xb") as stream:
        stream.write(gzip.compress(json.dumps(report, allow_nan=False, separators=(",", ":")).encode(), mtime=0))
    print(passed, report["cpu"])


if __name__ == "__main__":
    main()
