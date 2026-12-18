"""CL436. Public pre-contact forecasts from two historical game streams."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import arrival_clock as cam

ROOT = Path("artifacts/cl436_exit_warning")
BANK = Path("artifacts/cl242_recall_games/motor.npz")
STREAMS = {
    "ordinary": Path("artifacts/cl405_experience_attention/fixed/live-1.json.gz"),
    "queued": Path("artifacts/cl431_phase_preview/reset/live-1.json.gz"),
}
HORIZON = 6
HALF = np.array([.7625, .685])
ROLES = ("full", "cue", "height", "below")


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(shot):
    return tuple(shot[p + a] for p in ("pos_", "vel_", "w_vel_") for a in "xyz")


def features(observer, packets, encoders, refs, age, sign):
    """Input includes the state at cue +6. No command at that state is required."""
    assert len(packets) == len(encoders) == len(refs) == HORIZON + 1
    f = observer.predict(*cam.features(packets[0]))
    current = packets[-1]
    missing = current is None
    x = packets[0] if missing else current
    q = np.array(encoders[-1])
    cue = np.r_[f, sign]
    full = np.r_[cue, x, missing, age, q, q-encoders[-2], refs[-1]-q]
    return dict(full=full.tolist(), cue=cue.tolist(), height=[float(f[1])])


def landing(sequence):
    """Public label only. Stop at the first pair of adjacent outbound readings."""
    prior = False
    for i, x in enumerate(sequence):
        seen = x is not None and x[1] < 0 and x[4] > .5
        if prior and seen:
            p, v = np.array(x[:3]), np.array(x[3:])
            if p[2] <= .78:
                return None
            for _ in range(480):
                a = -.13*np.linalg.norm(v)*v - [0., 0., 9.81]
                nxt = p + (v + .5*a/240)/240
                if nxt[2] <= .78:
                    point = p + (nxt-p)*((p[2]-.78)/(p[2]-nxt[2]))
                    return dict(xy=point[:2].tolist(), offset=i)
                p, v = nxt, v+a/240
            return None
        prior = seen
    return None


def direction(xy):
    dx, dy = (np.asarray(xy)-[0., HALF[1]]) / HALF
    if abs(dx) > abs(dy):
        return "left" if dx < 0 else "right"
    return "short" if dy < 0 else "long"


def branch_check(actions, decision):
    """Counterfactual command array only. No native consequences inferred."""
    alternate = actions.copy()
    alternate[decision+1, 0] += -.1 if actions[decision+1, 0] >= 0 else .1
    assert np.max(abs(alternate)) <= .8
    first, = np.flatnonzero((alternate != actions).any(axis=1))
    assert first > decision
    return int(first)


def cases(name, data, observer, limits):
    stride, lo, hi = limits[:, :5]
    for game_index, game in enumerate(data["games"]):
        # Reconstruct delivery exactly as in visual_sync_games.check.
        delay = (8, 4, 0, 8)[game_index//4] if name == "queued" else 0
        offset = 0
        requests = iter(game["requests"])
        count = 0
        for point in game["points"]:
            obs = point["obs"]
            packets = [None if i < delay else obs[i-delay][1] for i in range(len(obs))]
            actions = np.array(point["actions"])
            assert len(actions) == len(obs)
            ref = np.asarray([r[3] for r in obs])
            np.testing.assert_allclose(ref[1:], np.clip(ref[:-1]+stride*actions[:-1,:5], lo, hi),
                                       rtol=0, atol=1.e-10)
            deliveries = point["placements"]["delivered"]
            assert len(deliveries) == point["offers"]
            for event in deliveries:
                req = next(requests)
                cue = req["tick"] - offset
                tick = cue + HORIZON
                assert 0 <= cue < tick < len(obs)-1
                age = point["ages"][tick] if name == "queued" else 0
                window = slice(cue, tick+1)
                inp = features(observer, packets[window], [v[2] for v in obs[window]],
                               ref[window], age, req["sign"])
                assert 60*inp["cue"][2] == req["clock"]
                first = branch_check(actions, tick)
                label = landing(packets[tick+1:cue+60])
                if label:
                    label["tick"] = tick+1+label.pop("offset")
                    assert label["tick"] > first
                # Everything below uses grading information only.
                hit = event["near_contact"]
                lead = hit["time"]*60-first if hit else None
                yield dict(launch=point["card"]["id"], leg=count, cue=cue, decision=tick,
                           divergence=first, inputs=inp, label=label, win=bool(event["near_landed"]),
                           contact=hit is not None, lead=lead, low=bool(hit and hit["ball"][2]<1.))
                count += 1
            offset += len(obs)
        assert next(requests, None) is None and count == game["returns"]+1


def predict(train, test, role, landing_model=False):
    if landing_model:
        train = [r for r in train if r["label"] is not None]
    field = "height" if role == "below" else role
    x, z = [np.array([r["inputs"][field] for r in rows]) for rows in (train, test)]
    y = np.array([r["label"]["xy"] if landing_model else float(not r["win"]) for r in train])
    mean, scale = x.mean(0), np.maximum(x.std(0), .005)
    x, z = (x-mean)/scale, (z-mean)/scale

    def gram(u):
        return np.exp(-.5*((u[:, None]-x[None])**2).mean(2)) + u@x.T/x.shape[1]

    coef = np.linalg.solve(gram(x)+.22*np.eye(len(x)), y-y.mean(0))
    return y.mean(0) + gram(z)@coef


def threshold(train, role):
    risk = []
    for uid in sorted({r["launch"] for r in train}):
        rest = [r for r in train if r["launch"] != uid]
        held = [r for r in train if r["launch"] == uid and r["win"]]
        if held:
            risk.extend(predict(rest, held, role))
    assert len(risk) == sum(r["win"] for r in train)
    return float(sorted(risk, reverse=True)[len(risk)//10])


def evaluate(train, test):
    assert {r["launch"] for r in train}.isdisjoint(r["launch"] for r in test)
    cuts = {}
    for role in ROLES:
        if role == "below":
            cuts[role] = 1.
            values = [r["inputs"]["height"][0] for r in test]
        else:
            cuts[role] = threshold(train, role)
            values = predict(train, test, role)
        for r, score, xy in zip(test, values, predict(train, test, role, True), strict=True):
            alert = score < 1. if role == "below" else score > cuts[role]
            r.setdefault("predictions", {})[role] = dict(score=float(score), alert=bool(alert),
                                                         xy=xy.tolist(), direction=direction(xy))
    return cuts


def assess(rows):
    wins = [r for r in rows if r["win"]]
    faults = [r for r in rows if not r["win"] and r["contact"]]
    misses = [r for r in rows if not r["contact"]]
    assert len(rows) == len(wins)+len(faults)+len(misses)
    stats = {}
    for role in ROLES:
        def alerts(group):
            return [r for r in group if r["predictions"][role]["alert"]]
        correct = [r for r in alerts(faults) if r["lead"] > 0 and r["label"]
                   and r["predictions"][role]["direction"] == direction(r["label"]["xy"])]
        stats[role] = dict(false=len(alerts(wins)), detected=len(alerts(faults)),
                           correct=len(correct), misses_warned=len(alerts(misses)))
    return dict(n=len(rows), wins=len(wins), faults=len(faults), misses=len(misses),
                unreadable=[sum(r["label"] is None for r in g) for g in (wins, faults, misses)],
                late=sum(r["contact"] and r["lead"] <= 0 for r in rows), stats=stats)


def summarize(rows):
    groups = dict(all=rows, opening=[r for r in rows if not r["leg"]],
                  second_third=[r for r in rows if r["leg"] in (1, 2)],
                  later=[r for r in rows if r["leg"]])
    for key, flag in (("low", True), ("other", False)):
        groups[key] = [r for r in groups["later"] if r["contact"] and r["low"] == flag]
    out = {key: assess(group) for key, group in groups.items()}
    later = out["later"]
    s = later["stats"]
    out["passed"] = (2*s["full"]["correct"] >= later["faults"]
                     and 10*s["full"]["false"] <= later["wins"]
                     and s["full"]["correct"] > s["height"]["correct"])
    return out


def report():
    start = process_time()
    files = {Path(__file__), Path(cam.__file__), BANK, ROOT/"PROTOCOL.md"}
    observer = cam.Memory()
    with np.load(BANK) as data:
        observer.coef[:] = data["coef"]
        limits = data["limits"]
    groups, identities, physical = {}, set(), set()
    for name, path in STREAMS.items():
        with gzip.open(path) as f:
            raw = json.load(f)
        files.add(path)
        assert all(digest(k) == v for k, v in raw["pins"].items())
        for game in raw["games"]:
            for p in game["points"]:
                uid, fp = p["card"]["id"], fingerprint(p["shot"])
                assert uid == p["shot"]["id"] and uid not in identities and fp not in physical
                identities.add(uid)
                physical.add(fp)
        groups[name] = list(cases(name, raw, observer, limits))
    assert list(map(len, groups.values())) == [66, 70]
    panels = {}
    for name, test in groups.items():
        train = next(v for k, v in groups.items() if k != name)
        cuts = evaluate(train, test)
        panels[name] = dict(cuts=cuts, **summarize(test))
    pins = {str(f.resolve().relative_to(Path.cwd())): digest(f) for f in files}
    return dict(panels=panels, rows=groups, passed=all(p["passed"] for p in panels.values()),
                feeds=len(physical), cpu=process_time()-start, pins=pins)


if __name__ == "__main__":
    result = report()
    (ROOT/"results.json").write_text(json.dumps(result, separators=(",", ":"), allow_nan=False)+"\n")
    for k, v in result["panels"].items():
        print(k, v["later"])
    print(result["passed"], result["cpu"])
