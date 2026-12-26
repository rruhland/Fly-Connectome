"""CL1550. Matched reissue of table movements and bounce requests with live encoders."""
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import cl1474_pair as windows, contact_budget, paired_lift, relative_inverse as motor
from . import stopping_room as guard
from .stopping_room import pitch, sim, source, third

ROOT = Path("artifacts/cl1550_relative_inverse")
PROTOCOL = ROOT / "PROTOCOL.md"
LOCK = "173d8269faf18af794b3282d8c161307910b62fda37d72c74ca378b4599015dd"
DONOR = ROOT.parent / "cl651_fresh_motion/carry/live-3.json.gz"
TEST = ROOT.parent / "cl641_follow_games/carry/live-0.json.gz"
ROLES = ("online", "cold", "frozen", "exchange", "direct", "feedback")
PITCH = slice(1, 4)
N, HOLD = 16, 15


def rounded(q):
    return np.floor(q[:, PITCH] / pitch.STEP + .5)


def neutral(row):
    p = np.array(row["params"])
    p[110:115] = 0.
    return p


def requests(path):
    games = json.loads(gzip.decompress(path.read_bytes()))["games"]
    out, missing = [], []
    for i, game in enumerate(games):
        items = []
        for j, point in enumerate(game["points"]):
            obs = point["obs"]
            for k in windows.anchors(obs):
                name = f"game{i}/point{j}/tick{k}"
                if k < N or k + N >= len(obs):
                    missing.append(name)
                    continue
                ref = np.array([x[3][PITCH] for x in obs[k-N:k+N+1:2]])
                goals = np.rint((ref - ref[:1]) / windows.TABLE_UNIT)
                tape = np.zeros((N + HOLD, 5))
                step = np.zeros(3)
                for t, goal in enumerate(goals[1:]):
                    u = tape[t-1, PITCH]
                    step = motor.bounded(goal - u, u, step, np.zeros(3), 4)
                    tape[t, PITCH] = u + step
                tape[N:] = tape[N-1]
                items.append((name, point["card"]["id"], tape))
        out.append(items)
    return out, missing


def population(practice, arms):
    state = motor.Dynamics()
    for game in practice:
        for _, _, tape in game:
            for p in arms:
                q = rounded(sim.measured(p, tape))
                taps = np.zeros((3, motor.TAPS))
                for v, d in zip(np.diff(tape[:, PITCH], axis=0, prepend=np.zeros((1, 3))),
                                np.diff(q, axis=0), strict=True):
                    motor.advance(taps, v)
                    state.learn(taps, d)
    return state


def mode(role):
    return role if role in ("direct", "feedback") else "inverse"


def execute(state, usual, role, p, requested, origin, start, stop, limits, learn=True):
    """Plant is confined to the harness. Current receipt precedes current write."""
    actor = motor.Movement(usual, state, origin, mode(role), learn)
    tape = requested.copy()
    prior = tape[start-1, PITCH] if start else np.zeros(3)
    np.testing.assert_array_equal(origin, prior)
    packets = []
    for j in range(start, len(tape)):
        if j == 0:
            q = np.zeros(3)  # neutral mechanical start for scaled table movements
        else:
            q = rounded(sim.measured(p, tape[:j]))[-1]
        packets.append(q)
        actor.receive(q)
        if j < stop:
            target = requested[j, PITCH]
            tape[j, PITCH] = actor.write(target - prior, limits[j-start])
            prior = target
        else:
            tape[j, PITCH] = actor.hold()
    measured = sim.measured(p, tape)
    np.testing.assert_array_equal(packets, rounded(measured)[start:-1])
    actor.receive(rounded(measured)[-1])
    if role == "direct":
        np.testing.assert_array_equal(tape, requested)
    u = tape[start:stop, PITCH]
    changes = np.diff(u, axis=0, prepend=origin[None])
    assert np.max(abs(tape)) <= 34 and np.max(abs(u-origin)) <= 34
    assert np.max(abs(changes)) <= 8
    assert np.all(abs(np.diff(changes, axis=0, prepend=np.zeros((1, 3)))) <= np.array(limits)[:, None])
    assert (tape[stop:, PITCH] == u[-1]).all()
    return tape, measured


def table(state, usual, role, game, p, arms):
    rows = []
    for name, launch, requests_ in game:
        tape, q = execute(state, usual, role, p, requests_, np.zeros(3), 0, N, [4]*N)
        goal = np.mean([sim.measured(a, requests_) for a in arms], axis=0)
        err = abs(q[1:N+1, PITCH] - goal[1:N+1, PITCH]) / pitch.STEP
        # Add the neutral initial reference to the public motion score.
        pad = np.vstack((np.zeros(5), tape))
        stats = paired_lift.motion(p, pad, 1, N+1)
        rows.append(dict(name=name, launch=launch, first=tape[0, PITCH].tolist(),
                         mae=float(err.mean()), early=float(err[:5].mean()), crossing=float(err[7].mean()),
                         passed=bool(err.mean() <= 1.), motion=stats, updates=state.updates,
                         commands=tape[:N, PITCH].astype(int).tolist()))
    return rows


def camera_requests(record, start, stop, body, base, follow):
    """Run the same frozen nominal skill for every corrected player."""
    trace = record["trace"][16:]
    origin = np.array(record["prefix"]["origin"][PITCH]) / pitch.STEP
    tape = np.array([t["issued"] for t in trace]) / pitch.STEP
    u, v = np.zeros(3), np.zeros(3)
    limits = []
    for j, t in enumerate(trace[start:stop], start):
        spec = pitch.prepare(t, body, base, follow)
        limits.append(spec[-1])
        v = guard.safe(pitch.advance(spec, u[None], v[None], 0.)[0], u, origin)
        u += v
        tape[j, PITCH] = origin + u
    tape[stop:, PITCH] = origin + u
    return tape, origin, limits


def drop(sessions, usual, panel, record, run, body, base, follow):
    start, stop = panel["start"], panel["stop"]
    p = np.array(panel["params"])
    requested, origin, limits = camera_requests(record, start, stop, body, base, follow)
    assert limits == [7]*(panel["k"]-start) + [4]*(stop-panel["k"])
    archive = np.array(panel["commands"][0], float)
    trace = record["trace"][16:]
    np.testing.assert_array_equal(archive * pitch.STEP, [t["issued"] for t in trace])
    np.testing.assert_allclose(sim.measured(p, archive)[:-1], [t["measured"] for t in trace], atol=1e-8, rtol=0)
    np.testing.assert_array_equal(rounded(sim.measured(p, archive))[start:-1]*pitch.STEP,
                                  [t["encoder"] for t in trace[start:]])
    tapes = {role: execute(s, usual, role, p, requested, origin, start, stop, limits,
                           learn=role != "frozen")[0] for role, s in sessions.items()}
    tapes["archive"] = archive
    h = run(p, np.stack(list(tapes.values())))
    np.testing.assert_allclose(h[-1, h[-1, :, 3] > 0], panel["checks"][0], rtol=0, atol=1e-7)
    deadline = (stop + p[107]) / 30.
    powered = contact_budget.counts(h[None], deadline)[0]
    rows = {}
    for (role, tape), contacts, hits in zip(tapes.items(), h, powered, strict=True):
        visible = contacts[(contacts[:, 3] > 0) & (contacts[:, 3] < deadline)]
        active = tape[start:stop, PITCH]
        rows[role] = dict(seed=panel["seed"], offer=panel["offer"], first=(active[0]-origin).tolist(),
                          commands=active.astype(int).tolist(), hits=int(hits), contacts=visible.tolist(),
                          motion=paired_lift.motion(p, tape, start, stop),
                          abrupt=bool(np.max(abs(active[-1]-active[-2])) > 4),
                          updates=sessions[role].updates if role in sessions else None)
    return rows


def history(usual, arms, games, series, run, base, follow):
    first, later = games
    p = neutral(series[0][0])
    state = motor.Dynamics(usual)
    initial = table(state, usual, "online", first, p, arms)
    sessions = {r:deepcopy(state) for r in ROLES}
    sessions["cold"] = motor.Dynamics(usual)
    sessions["exchange"].exchange()
    out = {r:[] for r in (*ROLES, "archive")}
    body = series[0][1]["local_body"]
    for panel, record in series:
        np.testing.assert_array_equal(neutral(panel)[31:107], p[31:107])
        for role, row in drop(sessions, usual, panel, record, run, body, base, follow).items():
            out[role].append(row)
    assert sessions["frozen"].updates == state.updates
    # Each probe begins from an identical copy of that role's post-drop memory.
    probes = {}
    for phase, game in (("repeated", first), ("new", later)):
        probes[phase] = {r:table(deepcopy(s), usual, r, game, p, arms) for r, s in sessions.items()}
    return dict(initial=initial, before=state.fit().tolist(), after=sessions["online"].fit().tolist(),
                bounce=out, **probes)


def mean(groups, field):
    return float(np.mean([np.mean([field(r) for r in g]) for g in groups]))


def motion(groups):
    def avg(src, key):
        return mean(groups, lambda r:r["motion"][src][key])

    def all_turns(src, key):
        return sum(r["motion"][src][key] for g in groups for r in g)

    return dict(hold_deg=mean(groups, lambda r:r["motion"]["hold_deg"]),
                **{src:dict(speed=avg(src, "speed"), jerk=avg(src, "jerk_per_speed"),
                            turns=all_turns(src, "reversals"), rapid=all_turns(src, "rapid"))
                   for src in ("measured", "issued")})


def score_table(groups, online):
    stats = {k:mean(groups, lambda r:r[k]) for k in ("mae", "early", "crossing")}
    changes = {"gain":[], "displaced":[]}
    for a, b in zip(groups, online, strict=True):
        for control, learner in zip(a, b, strict=True):
            assert learner["name"] == control["name"]
            if learner["passed"] != control["passed"]:
                changes["gain" if learner["passed"] else "displaced"].append(learner["name"])
    return dict(**stats, **changes, motion=motion(groups), passed=sum(r["passed"] for g in groups for r in g),
                first_motion=float(np.mean([g[0]["mae"] for g in groups])),
                n=sum(map(len, groups)), by_history=[mean([g], lambda r:r["mae"]) for g in groups])


def score_bounce(groups, online):
    hits = np.array([[r["hits"] for r in g] for g in groups])
    gain, displaced, changed, edits = [], [], [], []
    for a, b in zip(groups, online, strict=True):
        for control, learner in zip(a, b, strict=True):
            assert learner["seed"] == control["seed"]
            key = learner["seed"]
            if learner["hits"] != control["hits"]:
                (gain if learner["hits"] > control["hits"] else displaced).append(key)
            if learner["first"] != control["first"]:
                changed.append(key)
            different = np.any(np.array(control["commands"]) != learner["commands"], axis=1)
            if different.any():
                edits.append([key, int(np.argmax(different))])
    delta = np.array([sum(r["hits"] for r in g) for g in online]) - hits.sum(1)
    return dict(first=int(hits[:, 0].sum()), hits=int(hits.sum()), pairs=int((hits >= 2).sum()),
                open=int((hits > 0).sum()), triples=int((hits >= 3).sum()), fourth=int((hits >= 4).sum()),
                ordinary=sum(len(r["contacts"]) for g in groups for r in g),
                abrupt=sum(r["abrupt"] for g in groups for r in g), median=float(np.median(hits)),
                first_changed=changed, first_offer_changed=sum(g[0]["seed"] in changed for g in groups),
                gained=gain, displaced=displaced, first_edits=edits, by_offer=hits.sum(0).tolist(),
                by_history=hits.sum(1).tolist(), omit_best=int(delta.sum()-max(delta)), motion=motion(groups))


def report(rows):
    summary = {}
    for phase in ("bounce", "repeated", "new"):
        scorer = score_bounce if phase == "bounce" else score_table
        online = [r[phase]["online"] for r in rows]
        summary[phase] = {role:scorer([r[phase][role] for r in rows], online)
                          for role in rows[0][phase]}
    summary["initial"] = score_table([r["initial"] for r in rows],
                                     [r["repeated"]["online"] for r in rows])
    b = summary["bounce"]
    promoted = b["cold"]["first_offer_changed"] > 0
    promoted &= all(b["online"]["hits"] > v["hits"] and b["online"]["first"] >= v["first"]
                    and b["online"]["pairs"] >= v["pairs"] for r,v in b.items() if r != "online")
    promoted &= all(b[r]["omit_best"] > 0 for r in ("frozen", "cold"))
    for t in (summary["repeated"], summary["new"]):
        promoted &= t["online"]["mae"] <= t["frozen"]["mae"]
        promoted &= t["online"]["mae"] < t["direct"]["mae"]
    return summary, promoted


def main(output=ROOT/"results.json"):
    if sha256(PROTOCOL.read_bytes()).hexdigest() != LOCK:
        raise ValueError("Protocol changed")
    files = [Path(__file__), Path("tests/test_relative_inverse.py"), PROTOCOL, DONOR, TEST,
             source.PREFIX, third.PREFIX, pitch.BASE, pitch.FOLLOW, pitch.fork.CONTACT, pitch.fork.sim.CPP,
             *(Path(m.__file__) for m in (motor, windows, guard, paired_lift, source, third, pitch,
                                         pitch.fork, sim, sim.motion, contact_budget))]
    practice, missing = requests(DONOR)
    held, short = requests(TEST)
    assert not {i for g in practice for _,i,_ in g} & {i for g in held for _,i,_ in g}
    arms = [neutral(r) for r in json.loads(source.PREFIX.read_text())["panels"]["CL1502"]["rows"]
            if r["offer"] == 0]
    assert len(arms) == 4 and len(held) == 8
    policy, follow = json.loads(pitch.BASE.read_text()), json.loads(pitch.FOLLOW.read_text())["w"]
    donor = population(practice, arms)
    usual = donor.fit()
    print("Training", donor.updates, sim.cpu_time(), flush=True)
    cases = json.loads(third.PREFIX.read_text())["rows"]
    inactive, rows = [], []
    with pitch.fork.runtime() as run:
        for i in range(4):
            path = ROOT.parent/f"cl1519_preload_play/base-{i}.json.gz"
            files.append(path)
            live = json.loads(gzip.decompress(path.read_bytes()))
            assert not any(t["started"] for t in live[-1]["trace"])
            inactive.append(live[-1]["seed"])
            series = list(zip([r for r in cases if r["group"] == i], live[:-1], strict=True))
            assert len(series) == 6
            for j, (panel, record) in enumerate(series):
                assert panel["seed"] == record["seed"] and panel["offer"] == j
            rows.append(history(usual, arms, held[2*i:2*i+2], series, run, policy, follow))
            print(i, sim.cpu_time(), flush=True)
    summary, passed = report(rows)
    result = dict(summary=summary, passed=passed, rows=rows, usual=usual.tolist(),
                  donor_windows=sum(map(len, practice)), donor_updates=donor.updates,
                  exclusions=dict(practice=missing, held=short, inactive=inactive),
                  pins=source.pins(files), cpu=sim.cpu_time())
    with output.open("x") as stream:
        json.dump(result, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
    print("Advance", passed, "CPU", result["cpu"])


if __name__ == "__main__":
    main()
