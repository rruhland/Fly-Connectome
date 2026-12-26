"""CL1581. Factor prior motion out of CL1577's delayed pitch responses."""
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import reference_lead_score as audit
from .reference_lead import Memory, bounded

ROOT = Path("artifacts/cl1581_lead_credit")
PROTOCOL = ROOT / "PROTOCOL.md"
OLD = audit.ROOT / "results.json.gz"
PINS = {PROTOCOL: "26a321dbb2e76d2a206466084d05fcb1e4058b4f7d48c049401895f933adb1d3",
        OLD: "415e02944cf22693409fc93f30144a4b3a2ad0feb18bfa5011fe8d8928629b5d"}
PITCH = audit.PITCH
ROLES = ("carry", "cold", "frozen", "direct", "rate", "half",
         "within", "between", "previous", "first", "shifted")
PANELS = ("CL1519", "CL1502", "CL1508")


def add_completed(bank, u, start, stop, shift=False):
    """Insert one completed movement. Optionally break the temporal association."""
    a = bank.used
    actor = audit.lead.Movement(bank, u[start-1, PITCH] if start else np.zeros(3), rate=0.)
    for target in u[start:stop, PITCH]:
        actor.receive(target)
    if shift:
        bank.y[a:bank.used] = np.roll(bank.y[a:bank.used], 6)


def issue(sessions, donor, completed, u, start, stop, limits):
    out = {}
    prior = deepcopy(sessions["carry"])
    for role in ROLES:
        source = role
        if role == "between":
            source = "frozen"
            bank = prior
        elif role in ("within", "previous", "first", "shifted"):
            source = "carry"
            bank = deepcopy(donor)
            if role != "within" and completed:
                prev = completed[0 if role == "first" else -1]
                add_completed(bank, *prev, shift=role == "shifted")
        else:
            bank = sessions[role]
        _, stat = audit.play({source: bank}, source, u, start, stop, limits)
        out[role] = np.array(stat["commands"], float)
        if source == "carry" and role == "carry":
            sessions["carry"] = bank
    return out


def transport(sent, origin, delay, caps, clip=True):
    """Keep pending requests until their delivery time. Expiry clears the queue."""
    if not isinstance(delay, int) or delay < 0 or delay > len(sent):
        raise ValueError("Invalid integer delay")
    pending = np.vstack((np.tile(origin, (delay, 1)), sent[:len(sent)-delay]))
    if not clip:
        return pending
    delivered = np.empty_like(pending, float)
    v = q = np.zeros(3)
    for i, (want, limit) in enumerate(zip(pending, caps, strict=True)):
        v = bounded(want - origin - q, q, v, origin, limit)
        q = q + v
        delivered[i] = q + origin
    raw = np.diff(delivered, axis=0, prepend=origin[None])
    assert (abs(raw) <= 8).all() and max(abs(delivered).max(), abs(delivered - origin).max()) <= 34
    assert (abs(np.diff(raw, axis=0, prepend=np.zeros((1, 3)))) <= np.asarray(caps)[:, None]).all()
    if delay == 0:
        np.testing.assert_array_equal(sent, delivered)
    return delivered


def padded(u, values, a, b):
    tape = u.copy()
    tape[a:b, PITCH] = values
    tape[b:, PITCH] = values[-1]
    return tape


def difference(x, y):
    return np.flatnonzero(np.any(x != y, axis=1)).tolist()


def stats(motion):
    return [motion[k] for k in ("speed", "jerk_per_speed", "rapid", "reversals")]


def reissue(prior, run, r, log, sessions, bank, previous, body, base, follow, old):
    a, b = r["start"], r["stop"]
    u, origin, caps = prior.camera_requests(log, a, b, body, base, follow)
    np.testing.assert_array_equal(origin, u[a-1, PITCH])
    p = np.array(r["params"])
    archive = np.array(r["commands"][0])
    trace = log["trace"][16:]
    np.testing.assert_array_equal(archive * prior.pitch.STEP, [t["issued"] for t in trace])
    measured = prior.sim.measured(p, archive)
    np.testing.assert_allclose(measured[:-1], [t["measured"] for t in trace], atol=1e-8, rtol=0)
    np.testing.assert_array_equal(prior.rounded(measured)[a:-1]*prior.pitch.STEP,
                                  [t["encoder"] for t in trace[a:]])
    commands = issue(sessions, bank, previous, u, a, b, caps)
    previous.append((u, a, b))
    if old:
        for role in ROLES:
            if role in old:
                np.testing.assert_array_equal(commands[role], old[role]["commands"])
    tapes = {}
    for delay in (0, 1, 2):
        for role in ROLES:
            sent = commands[role]
            ideal = transport(sent, origin, delay, caps, False)
            actual = transport(sent, origin, delay, caps, True)
            tapes[delay, role, "actual"] = padded(u, actual, a, b)
            tapes[delay, role, "ideal"] = padded(u, ideal, a, b)
    h = run(p, np.stack((*tapes.values(), archive)))
    np.testing.assert_allclose(h[-1, h[-1, :, 3] > 0], r["checks"][0], atol=1e-7, rtol=0)
    deadline = (b + p[107])/30
    counts = prior.contact_budget.counts(h[None], deadline)[0]
    hits = dict(zip(tapes, counts[:-1].tolist(), strict=True))
    contact = {k: c[(c[:, 3] > 0) & (c[:, 3] < deadline)] for k, c in zip(tapes, h[:-1], strict=True)}
    results = {}
    for delay in (0, 1, 2):
        by_role = {}
        for role in ROLES:
            key, raw = (delay, role, "actual"), (delay, role, "ideal")
            if old and delay == 1 and role in old:
                assert hits[raw] == old[role]["hits"]
                np.testing.assert_allclose(contact[raw], old[role]["contacts"], atol=1e-7, rtol=0)
            applied = tapes[key][a:b, PITCH]
            clipped = difference(applied, tapes[raw][a:b, PITCH])
            changed = difference(applied, tapes[delay, "carry", "actual"][a:b, PITCH])
            path = prior.paired_lift.motion(p, tapes[key], a, b)
            by_role[role] = dict(hits=hits[key], raw=hits[raw], capped=clipped,
                contacts=contact[key].tolist(), ordinary=len(contact[key]),
                measured=stats(path["measured"]), applied=stats(path["issued"]),
                hold=path["hold_deg"], changed=changed[0] if changed else None)
        results[str(delay)] = by_role
    sent = {r: dict(commands=c.astype(int).tolist(), issued=results["0"][r]["applied"],
                    diff=difference(c, commands["carry"])) for r, c in commands.items()}
    return dict(seed=r["seed"], group=r["group"], offer=r["offer"], sent=sent, delay=results)


def aggregate(stats):
    a = np.array(stats)
    return dict(speed=float(a[:, 0].mean()), jerk=float(a[:, 1].mean()),
                rapid=int(a[:, 2].sum()), turns=int(a[:, 3].sum()))


def summarize(rows, delay):
    out = {}
    for role in ROLES:
        data = [r["delay"][str(delay)][role] for r in rows]
        hits = np.array([x["hits"] for x in data])
        raw = np.array([x["raw"] for x in data])
        diffs = {}
        for candidate in ("previous", "carry"):
            diff = np.array([r["delay"][str(delay)][candidate]["hits"] for r in rows]) - hits
            groups = diff.reshape(4, -1).sum(1)
            diffs[candidate] = dict(gained=[rows[i]["seed"] for i in np.flatnonzero(diff > 0)],
                                    lost=[rows[i]["seed"] for i in np.flatnonzero(diff < 0)],
                                    omit_best=int(groups.sum() - max(groups)))
        out[role] = dict(hits=int(hits.sum()), ordinary=sum(x["ordinary"] for x in data),
            first=int(hits.reshape(4, -1)[:, 0].sum()), history=hits.reshape(4, -1).sum(1).tolist(),
            ladder=[int((hits >= i).sum()) for i in (1, 2, 3, 4, 8)],
            issued=aggregate([r["sent"][role]["issued"] for r in rows]),
            applied=aggregate([x["applied"] for x in data]), measured=aggregate([x["measured"] for x in data]),
            hold=float(np.mean([x["hold"] for x in data])), raw=int(raw.sum()),
            capped=sum(bool(x["capped"]) for x in data), edits=sum(len(x["capped"]) for x in data),
            gains=[rows[i]["seed"] for i in np.flatnonzero(hits > raw)],
            losses=[rows[i]["seed"] for i in np.flatnonzero(hits < raw)], **diffs)
    return out


def criteria(summary):
    result = {}
    for panel in PANELS:
        scores = summary[panel]["1"]
        x, y = scores["previous"], scores["within"]
        result[panel] = dict(gain=all(x["hits"] > scores[r]["hits"] for r in ("within", "shifted")),
                             retain=not y["previous"]["lost"],
                             turns=x["measured"]["rapid"] <= y["measured"]["rapid"])
    result["CL1519"]["omit"] = all(summary["CL1519"]["1"][r]["previous"]["omit_best"] > 0
                                      for r in ("within", "shifted"))
    return result


def main(output=ROOT/"results.json.gz"):
    from . import relative_inverse_score as prior
    for path, pin in PINS.items():
        assert sha256(path.read_bytes()).hexdigest() == pin
    old = json.loads(gzip.decompress(OLD.read_bytes()))
    files = [*PINS, Path(__file__), Path("tests/test_lead_credit.py")]
    for source, pin in old["pins"].items():
        if source != audit.logs.SOURCE:
            assert sha256(Path(source).read_bytes()).hexdigest() == pin
            files.append(Path(source))
    originals = {r["key"]:r["roles"] for r in old["rows"]["bounce"]}
    bank = Memory()
    training, _ = prior.requests(prior.DONOR)
    for game in training:
        for _, _, u in game:
            add_completed(bank, u, 0, prior.N)
    assert bank.used == old["examples"]
    base = json.loads(prior.pitch.BASE.read_text())
    follow = json.loads(prior.pitch.FOLLOW.read_text())["w"]
    cases = json.loads(prior.source.PREFIX.read_text())["panels"]
    cases["CL1519"] = json.loads(prior.third.PREFIX.read_text())
    rows, excluded = {}, {}
    with prior.pitch.fork.runtime() as run:
        for panel in PANELS:
            rows[panel] = []
            excluded[panel] = []
            loc = ("cl1519_preload_play/base" if panel=="CL1519"
                   else panel.lower()+"_release_learning/online")
            for group in range(4):
                sessions, previous = audit.banks(bank), []
                path = ROOT.parent/f"{loc}-{group}.json.gz"
                files.append(path)
                live = json.loads(gzip.decompress(path.read_bytes()))
                assert not any(t["started"] for t in live[-1]["trace"])
                excluded[panel].append(live[-1]["seed"])
                body = live[0]["local_body"]
                group_cases = [r for r in cases[panel]["rows"] if r["group"] == group]
                for j, (r, log) in enumerate(zip(group_cases, live[:-1], strict=True)):
                    assert r["seed"] == log["seed"] and r["offer"] == j
                    ref = originals[r["seed"]] if panel == "CL1519" else None
                    rows[panel].append(reissue(prior, run, r, log, sessions, bank, previous,
                                               body, base, follow, ref))
            print("Finished", panel, prior.sim.cpu_time(), flush=True)
    summary = {k:{str(d):summarize(rows[k], d) for d in (0, 1, 2)} for k in PANELS}
    checks = criteria(summary)
    report = dict(pins=prior.source.pins(files), summary=summary, checks=checks, excluded=excluded,
                  rows=rows, cpu=prior.sim.cpu_time(), motion_fields=["speed", "jerk_per_speed", "rapid", "turns"])
    with output.open("xb") as f:
        f.write(gzip.compress(json.dumps(report, allow_nan=False, separators=(",", ":")).encode(), mtime=0))
    print(checks, report["cpu"])


if __name__ == "__main__":
    main()
