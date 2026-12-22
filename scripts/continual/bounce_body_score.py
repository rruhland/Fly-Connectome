"""Reproducible prequential evaluation on public CL651/692/694 records."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .bounce_body import Body, Reading, STRIDE, UNIT, table_prior

ROOT = Path("artifacts/real_bouncing/body01")
TABLE = Path("artifacts/cl651_fresh_motion/carry/live-3.json.gz")
PANELS = ("cl692_second_encounter", "cl694_encounter_repeat")
ROLES = ("online", "frozen", "cold", "broken", "stationary", "velocity")


def load(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return json.load(f)


def enc(q):
    return UNIT*np.rint(np.asarray(q)/UNIT)


def episode(q, refs):
    """Reference at index t is the setpoint BEFORE the issued change at t."""
    q = enc(q)
    refs = np.asarray(refs)
    r = np.diff(refs, axis=0)
    zero = np.zeros(5)
    for t in range(0, len(q)-1, 2):
        prev = q[max(t-1, 0)]
        yield (Reading(prev, prev-q[max(t-3, 0)], refs[t],
                       r[t-1] if t else zero, r[t-2] if t else zero),
               r[t], q[t+1]-prev)


def table():
    games = load(TABLE)["games"][:8]
    if len(games) != 8 or not all(g["complete"] for g in games):
        raise ValueError("Incomplete CL651 panel")
    for game in games:
        for point in game["points"]:
            _, _, q, ref = zip(*point["obs"])
            yield episode(q, ref)


def drop(path):
    d = load(path)["record"]
    q = np.array([r[1] for r in d["history"]])
    u = np.array(d["tape"]["actions"])[:, :5]
    if len(u) != len(q) or u[1::2].any():
        raise ValueError("Unexpected command clock")
    refs = q[0]+np.vstack((np.zeros(5), np.cumsum(STRIDE*u, axis=0)))
    return list(episode(q, refs))


def score(rows, prior, role):
    model = Body(None if role == "cold" else prior)
    errors, eligible, moving = [], [], []
    for obs, u, delta in rows:
        model.observe(obs.q, obs.ref, obs.recent, obs.older,
                      learn=role != "frozen", broken=role == "broken")
        pred = model.commit(u)
        if role == "velocity":
            pred = obs.motion
        elif role == "stationary":
            pred = np.zeros(5)
        err = np.abs(pred-delta)*1000
        errors.append(err.mean())
        mask = abs(u) >= UNIT-1.e-10
        if mask.any():
            eligible.append(err.mean())
            moving.extend(err[mask])
    if len(eligible) < 5:
        raise ValueError("Insufficient eligible commands")
    return dict(first=eligible[0], five=np.mean(eligible[:5]), issued=np.mean(eligible),
                moving=np.mean(moving), all_ticks=np.mean(errors), count=len(eligible))


def intervention(a, b, prior):
    model = Body(prior)
    for i, ((obs, u, delta), (other, v, second)) in enumerate(zip(a,b)):
        if not np.array_equal(obs.q, other.q):
            raise ValueError("Encoder divergence before action")
        model.observe(obs.q, obs.ref, obs.recent, obs.older)
        if not np.allclose(u, v, atol=1.e-10, rtol=0):
            predicted = model.predict(u)-model.predict(v)
            actual = delta-second
            return dict(tick=2*i, error=np.abs(predicted-actual).mean()*1000,
                        zero=np.abs(actual).mean()*1000, counts=np.rint(actual/UNIT).astype(int).tolist())
        model.commit(u)
    return None


def report():
    prior, n = table_prior(table())
    drops, files = [], [TABLE]
    for panel in PANELS:
        for i in range(4):
            paths = [Path("artifacts")/panel/f"{role}-{i}.json.gz" for role in ("reset","frozen")]
            files.extend(paths)
            rows, alternate = map(drop, paths)
            drops.append(dict(panel=panel, index=i, scores={r:score(rows, prior, r) for r in ROLES},
                              intervention=intervention(rows, alternate, prior)))

    def means(group):
        return {r:{k:np.mean([d["scores"][r][k] for d in group])
                   for k in ("first","five","issued","moving","all_ticks")} for r in ROLES}

    contrasts = {}
    for control in ("frozen","cold","broken"):
        pairs = np.array([[d["scores"][r]["five"] for r in (control, "online")] for d in drops])
        gains = pairs[:,0]-pairs[:,1]
        gain = gains.mean()/pairs[:,0].mean()
        leave = (gains.sum()-gains.max())/(len(gains)-1)
        contrasts[control] = dict(fractional_gain=gain, without_best=leave,
                                  wins=int(sum(gains>0)), losses=int(sum(gains<0)),
                                  passed=bool(gain>=.1 and leave>0))
    paired = [d["intervention"] for d in drops if d["intervention"] is not None]
    return dict(training_exchanges=n, prior=prior.tolist(), drops=drops,
                means=means(drops), by_panel={p:means([d for d in drops if d["panel"]==p]) for p in PANELS},
                comparisons=contrasts, passed=all(contrasts[k]["passed"] for k in ("frozen","cold")),
                effects=dict(pairs=len(paired), ties=sum(not any(d["counts"]) for d in paired),
                             error=np.mean([d["error"] for d in paired]), zero=np.mean([d["zero"] for d in paired])),
                hashes={path.resolve().relative_to(Path.cwd()).as_posix():sha256(path.read_bytes()).hexdigest()
                        for path in files+[Path(__file__),Path(__file__).with_name("bounce_body.py"),ROOT/"PROTOCOL.md"]})


if __name__ == "__main__":
    result = report()
    (ROOT/"results.json").write_bytes((json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
    print(json.dumps({k:result[k] for k in ("training_exchanges","means","comparisons","effects")}, indent=2))
