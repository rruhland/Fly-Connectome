"""CL1577. Request-only learning under an explicit one-exchange pitch queue."""
from copy import deepcopy
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import numpy as np

from . import hold_forecast as logs, reference_lead as lead

ROOT = Path("artifacts/cl1577_reference_lead")
PLAN = ROOT / "PROTOCOL.md"
LOCK = "12fe7ffe811e499dc1cb57be112ba9a22a878746d69ea51d85f1aab614c3d6e1"
DESK = "51d398bea6233bae466690045d460c6696e69ab07e6838a22b85e893bf622720"
PITCH = slice(1, 4)
RATES = {"direct": 0., "half": .5, "rate": 1., "timely": 0.}
ROLES = ("carry", "frozen", "cold", "reset", "wrong", *RATES)
LEARN = ("carry", "cold", "reset", "wrong", "before")


def banks(donor):
    sessions = {r: deepcopy(donor) if r in ("carry", "wrong", "frozen") else lead.Memory()
                for r in ROLES}
    sessions["wrong"].reverse()
    return sessions


def begin(sessions, role, origin):
    if role == "reset":
        sessions[role] = lead.Memory()
    return lead.Movement(sessions[role], origin, learn=role in LEARN, rate=RATES.get(role))


def scored_predictions(targets, origin, predictions):
    actual = np.diff(targets, axis=0)
    current = np.diff(targets, axis=0, prepend=origin[None])[:-1]
    pred = np.asarray(predictions)[:-1]
    e = abs(actual - pred)
    reverse = (actual*current < 0) & (abs(current) >= 1.) & (abs(actual) >= 1.)
    call = (pred*current < 0) & (abs(current) >= 1.) & (abs(pred) >= 1.)
    return dict(n=len(actual), mae=float(e.mean()), early=float(e[:5].mean()),
                reverse=int(reverse.sum()), caught=int((call & reverse).sum()),
                false=int((call & ~reverse).sum()))


def predict_desk(donor, step, recording):
    sessions = banks(donor)
    rows = []
    for key, tape in logs.read(StringIO(recording)):
        out = {}
        targets = np.array([u for _, u, _ in tape])/step
        for role in ROLES[:-1]:
            actor = begin(sessions, role, np.zeros(3))
            predictions = [actor.receive(u) for u in targets]
            out[role] = scored_predictions(targets, actor.origin, predictions)
        rows.append(dict(key=int(key), roles=out))
    assert [r["key"] for r in rows] == list(range(41, 59))
    return rows


def play(sessions, role, requests, start, stop, limits):
    """Only the harness can see entire requests. The actor reads one row at a time."""
    origin = requests[start-1, PITCH] if start else np.zeros(3)
    actor = begin(sessions, role, origin)
    targets = requests[start:stop, PITCH]
    sent, forecasts = zip(*(actor.write(u, limit)
                            for u, limit in zip(targets, limits, strict=True)))
    sent = np.array(sent)
    if role in ("direct", "timely"):
        np.testing.assert_array_equal(sent, targets)
    delta = np.diff(sent, axis=0, prepend=origin[None])
    acc = np.diff(delta, axis=0, prepend=np.zeros((1, 3)))
    assert (abs(acc) <= np.asarray(limits)[:, None]).all()
    assert abs(delta).max() <= 8 and max(abs(sent).max(), abs(sent-origin).max()) <= 34
    applied = requests.copy()
    if role != "timely":
        applied[start, PITCH] = origin
        applied[start+1:stop, PITCH] = sent[:-1]
        applied[stop:, PITCH] = applied[stop-1, PITCH]
    applied_delta = np.diff(applied[start:stop, PITCH], axis=0, prepend=origin[None])
    changes = np.diff(applied_delta, axis=0, prepend=np.zeros((1, 3)))
    changed = np.flatnonzero(np.any(sent != targets, axis=1))
    stats = dict(prediction=scored_predictions(targets, origin, forecasts),
                 first_edit=int(changed[0]) if changed.size else None,
                 edits=len(changed), discarded=bool(delta[-1].any() and role != "timely"),
                 applied_over_current_cap=int((abs(changes) > np.asarray(limits)[:, None]).any(1).sum()),
                 commands=sent.astype(int).tolist())
    return applied, stats


def motion(prior, p, tape, stats, start, stop):
    # CL1513 needs the initial sent posture for its first increment.
    sent = tape.copy()
    sent[start:stop, PITCH] = stats["commands"]
    if not start:
        pad = np.zeros((1, 5))
        # No extra silent interval before the physical table movement.
        physical = prior.sim.measured(p, tape)
        padded = np.vstack((pad, tape))
        scored = prior.paired_lift.motion(p, padded, 1, stop+1)
        np.testing.assert_allclose(prior.sim.measured(p, padded)[1:], physical, atol=1e-10, rtol=0)
        cmd = prior.paired_lift.motion(p, np.vstack((pad, sent)), 1, stop+1)
    else:
        scored = prior.paired_lift.motion(p, tape, start, stop)
        cmd = prior.paired_lift.motion(p, sent, start, stop)
    scored["applied"] = scored["issued"]
    scored["issued"] = cmd["issued"]
    return scored


def drop(prior, run, panel, record, sessions, params, base, follow, original):
    a, b = panel["start"], panel["stop"]
    nominal, _, limits = prior.camera_requests(record, a, b, params, base, follow)
    archive = np.array(panel["commands"][0], float)
    p = np.array(panel["params"])
    trace = record["trace"][16:]
    np.testing.assert_array_equal(archive * prior.pitch.STEP, [t["issued"] for t in trace])
    measured = prior.sim.measured(p, archive)
    np.testing.assert_allclose(measured[:-1], [t["measured"] for t in trace], atol=1e-8, rtol=0)
    np.testing.assert_array_equal(prior.rounded(measured)[a:-1]*prior.pitch.STEP,
                                  [t["encoder"] for t in trace[a:]])
    assert original["seed"] == panel["seed"] == record["seed"]
    np.testing.assert_array_equal(nominal[a:b, PITCH], original["commands"])
    tapes, stats = zip(*(play(sessions, r, nominal, a, b, limits) for r in ROLES))
    np.testing.assert_array_equal(tapes[-1], nominal)
    all_h = run(p, np.stack((*tapes, archive)))
    np.testing.assert_allclose(all_h[-1, all_h[-1, :, 3] > 0], panel["checks"][0],
                               rtol=0, atol=1e-7)
    deadline = (b+p[107])/30
    counts = prior.contact_budget.counts(all_h[None], deadline)[0]
    assert counts[-2] == original["hits"]
    out = {}
    for role, tape, stat, h, hits in zip(ROLES, tapes, stats, all_h[:-1], counts[:-1], strict=True):
        visible = h[(h[:, 3] > 0) & (h[:, 3] < deadline)]
        powered = visible[1:, 0] > .05
        ladder = [int(np.cumprod(powered & (visible[1:, 1] >= floor)).sum())
                  for floor in (.04, .045, .05)]
        assert ladder[1] == hits
        out[role] = dict(**stat, hits=int(hits), ladder=ladder, ordinary=len(visible),
                         contacts=visible.tolist(), motion=motion(prior, p, tape, stat, a, b))
    return dict(key=panel["seed"], history=panel["group"], offer=panel["offer"], roles=out)


def make_probes(previous):
    prior = previous.prior
    games = json.loads(gzip.decompress(previous.PROBES.read_bytes()))["games"]
    windows, _ = prior.requests(previous.PROBES)
    probes = []
    for game, entries in zip(games, windows, strict=True):
        name, launch, commands = entries[0]
        assert "/point0/" in name
        center = game["points"][0]["obs"][int(name.split("tick")[1])][2]
        probes.append((name, launch, commands, center))
    ids = {x[1] for x in probes}
    assert len(probes) == len(ids) == 24
    donor = json.loads(gzip.decompress(prior.DONOR.read_bytes()))["games"]
    assert not ids & {x["card"]["id"] for g in donor for x in g["points"]}
    return probes


def table(previous, arm, p, sessions, probe, history):
    prior = previous.prior
    key, launch, u, center = probe
    n = prior.N
    goal = prior.sim.measured(p, u)
    desired = previous.target(arm, center, goal)
    out = {}
    for role, memory in sessions.items():
        tape, stat = play({role: deepcopy(memory)}, role, u, 0, n, [4]*n)
        q = prior.sim.measured(p, tape)
        pair = arm.pose(desired["origin"] + np.deg2rad(q[7:9]))
        actual = 30000. * (pair[1, :3]-pair[0, :3]) @ desired["normal"]
        error = abs(actual - desired["speed"])
        assert role != "timely" or error < 1e-12
        out[role] = dict(**stat, speed=float(actual), error=float(error),
                         center_mm=float(1000*np.linalg.norm(pair[1, :3] - desired["center"])),
                         motion=motion(prior, p, tape, stat, 0, n))
    return dict(key=key, launch=launch, history=history, target=float(desired["speed"]), roles=out)


def average(rows, key):
    return float(np.mean([r[key] for r in rows]))


def accuracy(rows):
    return dict(**{k: average(rows, k) for k in ("mae", "early")},
                **{k: sum(r[k] for r in rows) for k in ("n", "reverse", "caught", "false")})


def summarize(rows, phase):
    out = {}
    carry = [r["roles"]["carry"] for r in rows]
    for role in rows[0]["roles"]:
        a = [r["roles"][role] for r in rows]
        if phase == "desk":
            out[role] = accuracy(a)
            continue
        comparison = {}
        for src in ("issued", "applied", "measured"):
            axis = [r["motion"][src] for r in a]
            comparison[src] = dict(speed=average(axis, "speed"), jerk=average(axis, "jerk_per_speed"),
                turns=sum(r["reversals"] for r in axis), rapid=sum(r["rapid"] for r in axis),
                axes=np.sum([r["axis_turns"] for r in axis], axis=0).tolist())
        comparison["travel"] = average([r["motion"] for r in a], "hold_deg")
        report = dict(prediction=accuracy([r["prediction"] for r in a]), motion=comparison,
                      edits=sum(r["edits"] for r in a), first=sum(r["first_edit"] == 0 for r in a),
                      cap=sum(r["applied_over_current_cap"] for r in a), changes=[], first_differences=[])
        keys = []
        for row, left, right in zip(rows, carry, a, strict=True):
            changes = np.flatnonzero(np.any(np.array(left["commands"]) != right["commands"], axis=1))
            key = [row["history"], row["key"]]
            if len(changes):
                report["changes"].append(key)
                report["first_differences"].append(int(changes[0]))
            keys.append(key)
        if phase == "bounce":
            hits = np.array([r["hits"] for r in a])
            delta = np.array([r["hits"] for r in carry]) - hits
            history = delta.reshape(4, 6).sum(1)
            report.update(hits=int(hits.sum()), median=float(np.median(hits)),
                ordinary=sum(r["ordinary"] for r in a),
                by_offer=hits.reshape(4, 6).sum(0).tolist(), by_history=hits.reshape(4, 6).sum(1).tolist(),
                run=[int((hits >= k).sum()) for k in (1, 2, 3, 4, 8)],
                ladder=np.sum([r["ladder"] for r in a], axis=0).tolist(),
                histories_won=int((history > 0).sum()), omit_best=int(history.sum()-history.max()),
                discarded=sum(r["discarded"] for r in a))
        else:
            errors = np.array([r["error"] for r in a])
            delta = (np.array([r["error"] for r in carry]) <= 10).astype(int) - (errors <= 10)
            report.update(speed_mae=float(errors.mean()), passes=int((errors <= 10).sum()),
                          center_mm=average(a, "center_mm"))
        report.update(gained=[keys[i] for i in np.flatnonzero(delta > 0)],
                      displaced=[keys[i] for i in np.flatnonzero(delta < 0)])
        out[role] = report
    return out


def criteria(b, t, d):
    x, y = b["carry"], b["direct"]
    m, ref = (r["motion"]["measured"] for r in (x, y))
    return dict(
        gain=all(x["hits"] > b[r]["hits"] for r in ROLES[1:-1]),
        histories=all(b[r]["histories_won"] >= 2 and b[r]["omit_best"] > 0 for r in ("cold", "frozen")),
        retention=x["by_offer"][0] >= y["by_offer"][0] and x["run"][1] >= y["run"][1],
        smooth=m["rapid"] <= ref["rapid"] and m["jerk"] <= ref["jerk"] and
               .9 <= m["speed"]/ref["speed"] <= 1.1,
        speed=t["carry"]["speed_mae"] <= t["before"]["speed_mae"] and
              t["carry"]["speed_mae"] < t["direct"]["speed_mae"] and not t["before"]["displaced"],
        desk=d["carry"]["mae"] <= .9*min(d["half"]["mae"], d["rate"]["mae"]) and
             d["carry"]["mae"] < d["direct"]["mae"])


def main(output=ROOT / "results.json.gz"):
    from scripts.experimental import tt1065_rotary_transfer as body
    from . import first_return_speed as previous
    prior = previous.prior
    assert sha256(PLAN.read_bytes()).hexdigest() == LOCK
    for path, digest in previous.LOCK.items():
        assert sha256(path.read_bytes()).hexdigest() == digest
    history = json.loads(previous.HISTORY.read_text())
    for path, digest in history["pins"].items():
        assert sha256(Path(path).read_bytes()).hexdigest() == digest
    recording = logs.recorded()
    assert sha256(recording.encode()).hexdigest() == DESK
    files = [PLAN, Path(__file__), Path("tests/test_reference_lead.py"), Path(lead.__file__),
             Path(logs.__file__), Path(previous.__file__), Path(body.__file__), body.MODEL,
             *previous.LOCK, *map(Path, history["pins"])]
    pins = prior.source.pins(files)
    pins[logs.SOURCE] = DESK
    practice, missing = prior.requests(prior.DONOR)
    memory = lead.Memory()
    for game in practice:
        for _, _, tape in game:
            actor = lead.Movement(memory, np.zeros(3), rate=0.)
            for command in tape[:prior.N, PITCH]:
                actor.receive(command)
    assert memory.used == history["donor_windows"] * 6 * (prior.N-1)
    profiles = json.loads(prior.third.PREFIX.read_text())["rows"]
    base = json.loads(prior.pitch.BASE.read_text())
    follow = json.loads(prior.pitch.FOLLOW.read_text())["w"]
    arm = body.Arm()
    probes = make_probes(previous)
    bounce, returned, excluded = [], [], []
    with prior.pitch.fork.runtime() as run:
        for group in range(4):
            sessions = banks(memory)
            path = ROOT.parent/f"cl1519_preload_play/base-{group}.json.gz"
            live = json.loads(gzip.decompress(path.read_bytes()))
            assert not any(t["started"] for t in live[-1]["trace"])
            excluded.append(live[-1]["seed"])
            cases = [r for r in profiles if r["group"] == group]
            original = history["rows"][group]["bounce"]["direct"]
            p = prior.neutral(cases[0])
            for i, (panel, record, old) in enumerate(zip(cases, live[:-1], original, strict=True)):
                assert i == panel["offer"]
                np.testing.assert_array_equal(prior.neutral(panel)[31:107], p[31:107])
                bounce.append(drop(prior, run, panel, record, sessions,
                                   live[0]["local_body"], base, follow, old))
            sessions["before"] = memory
            assert sessions["frozen"].used == memory.used
            assert sessions["carry"].used - sessions["cold"].used == memory.used
            assert sessions["wrong"].used == sessions["carry"].used
            returned.extend(table(previous, arm, p, sessions, probe, group) for probe in probes)
            print("Finished group", group, prior.sim.cpu_time(), flush=True)
    desk = predict_desk(memory, prior.pitch.STEP, recording)
    b = summarize(bounce, "bounce")
    t = summarize(returned, "return")
    d = {k: summarize(a, "desk") for k, a in (("first", desk[:1]), ("all", desk), ("later", desk[-8:]))}
    checks = criteria(b, t, d["later"])
    result = dict(advance=all(checks.values()), checks=checks, summary=dict(bounce=b, table=t, desk=d),
                  rows=dict(bounce=bounce, table=returned, desk=desk), pins=pins, examples=memory.used,
                  exclusions=dict(training=missing, inactive=excluded), cpu=prior.sim.cpu_time())
    assert prior.source.pins(files) == {k: v for k, v in pins.items() if k != logs.SOURCE}
    data = json.dumps(result, allow_nan=False, separators=(",", ":")).encode()
    with output.open("xb") as f:
        f.write(gzip.compress(data, mtime=0))
    print(checks, result["cpu"])


if __name__ == "__main__":
    main()
