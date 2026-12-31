"""CL1941. Identify a response before first use and test compensation on the same arm."""
import argparse
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import ready_information as agent, ready_information_fit as fit, ready_information_screen as screen
from .ready_information_fit import source, previous, ROOT

ROLES = ("raw", "learned", "fixed", "negative", "idle", "erase", "wrong", "frozen", "prior", "oracle")
FILMS = [Path(f"artifacts/cl1916_recognize_motion/rehearsal/{law}/active-{i}.json.gz")
         for law in ("constant", "speed") for i in range(24)]
PINS = ROOT/"trial.sha256"
TRIAL = ROOT/"trial.json.gz"
SUMMARY = ROOT/"summary.json"


def truth(z):
    """Interpolation in timing between nominal and the earlier or later extreme."""
    return np.stack([np.maximum(-z, 0.), 1.-abs(z), np.maximum(z, 0.)], axis=-1)


def scenes():
    rng = np.random.default_rng(fit.SEED+1)
    keys = set(json.loads(fit.FIT.read_text())["keys"])
    t = [(k, u) for k, u in previous.tables() if k not in keys]
    rng.shuffle(t)
    records = []
    for key, u in t[:48]:
        records.append(dict(key=key, cluster="game"+key.split("/")[0], task="table",
                            name=key, request=fit.bound_request(u)))
    for f in FILMS:
        r, = source.read(f)
        t = r["trace"]
        j = next((k for k, row in enumerate(t) if row["started"]), None)
        u = np.zeros((31, 3))
        if j is not None:
            p = np.array([row["issued"][1:4] for row in t[j-1:j+16]])*4096/360.
            assert p.shape == (17, 3) and np.all(np.rint(p) == p)
            u[:16] = np.diff(p, axis=0)
        records.append(dict(key=str(f), cluster=f.stem.split(".")[0], task="bounce",
                            name=f.parent.name, request=fit.bound_request(u)))
    assert len(records) == 96
    n = len(records)
    environment = dict(phase=rng.uniform(-.5, .5, (n, 1, 3)), noise=rng.normal(0., .12, (n, 55, 3)),
                       timing=rng.uniform(-1., 1., (n, 3)), gain=rng.uniform(.95, 1.05, (n, 3)))
    return records, environment


def motions(data):
    probe = fit.pulse(data["preparation"]["best"]["pattern"])
    fixed = fit.pulse(fit.FIXED)
    patterns = dict(learned=probe, fixed=fixed, negative=-probe,
                    erase=probe, wrong=probe, frozen=probe)
    return np.stack([patterns.get(role, np.zeros_like(probe)) for role in ROLES])


def calibration(probes, step, env, z, gain):
    pred = agent.responses(probes, step)
    y = np.einsum("ktah,nah->nkta", pred, truth(z))*gain[:, None, None, :]
    np.testing.assert_allclose(y[:, :, -3:], 0., atol=1.e-10)
    q = np.floor(y+env["phase"][:, None]+env["noise"][:, None, :24]+.5)
    scores = [np.zeros((*q.shape[:2], 3, 3))]
    for j in range(24):
        scores.append(agent.evidence(scores[-1], pred[:, j], q[:, :, j]))
    logp = scores[-1].copy()
    logp[:, ROLES.index("erase")] = 0.
    logp[:, ROLES.index("wrong")] = logp[:, ROLES.index("wrong"), :, ::-1].copy()
    return dict(q=q, y=y, mass=agent.probability(np.stack(scores, axis=2))), logp


def moves(plans, env, step, probes, weights, initial, actual, gain):
    calib, score = calibration(probes, step, env, initial, gain)
    n, k = len(plans), len(ROLES)
    request = np.stack([r["request"] for r in plans])
    poses = truth(actual)
    w = np.tile(weights, (n, k, 1))
    w[:, 0] = 0.
    actor = agent.Rate(w.reshape(-1, 9))
    writes, reads, measured, estimates, masses = [], [], [], [], []
    for j in range(31):
        mass = agent.probability(score)
        mass[:, -1] = poses
        masses.append(mass)
        desired = np.repeat(request[:, j], k, axis=0)
        write = actor.act(desired, mass.reshape(n*k, 3, 3), j >= 16)
        writes.append(write.reshape(n, k, 3))
        pred = agent.responses(np.stack(writes, axis=2), step)[:, :, -1]
        estimates.append((pred*mass).sum(axis=-1))
        y = np.einsum("nkah,nah->nka", pred, poses)*gain[:, None]
        q = np.floor(y+env["phase"]+env["noise"][:, None, 24+j]+.5)
        measured.append(y)
        reads.append(q)
        updated = agent.evidence(score, pred, q)
        for role in ("frozen", "prior", "oracle", "raw"):
            updated[:, ROLES.index(role)] = score[:, ROLES.index(role)]
        score = updated
    u = np.stack(writes, axis=2)
    y = np.stack(measured, axis=2)
    # Verify the full trajectory without invoking the causal actor.
    verification = agent.responses(u, step)
    np.testing.assert_allclose(y, (verification*poses[:, None, None]).sum(-1)*gain[:, None, None],
                               atol=1.e-10)
    np.testing.assert_array_equal(u[:, 0], request)
    np.testing.assert_array_equal(u[:, ROLES.index("erase")], u[:, ROLES.index("idle")])
    assert abs(u).max() <= 8 and abs(u.cumsum(2)).max() <= 34
    assert abs(np.diff(u, axis=2, prepend=0.)).max() <= 4 and not u[:, :, 17:].any()
    assert np.all(u[:, :, 16] == np.sign(u[:, :, 15])*np.maximum(0., abs(u[:, :, 15])-4.))
    energy = (u**2).sum(-1).cumsum(2)+np.sum(np.maximum(0., abs(u)-4.)**2, axis=-1)
    assert np.all(energy <= energy[:, :1])
    return dict(ready=calib, u=u, q=np.stack(reads, axis=2), y=y,
                forecast=np.stack(estimates, axis=2), mass=np.stack(masses, axis=2),
                initial=initial, actual=actual, gain=gain)


def verify_desk(step):
    from . import directional_response as witness
    curves = source.read(fit.ARCHIVE)["curves"]
    n, quiet = 0, 0
    for r in source.read(source.SOURCE)["desk"]:
        u = np.array(r["u"])
        n += len(u)
        pred = agent.responses(u, step)
        for j, name in enumerate(fit.MODES):
            independently = witness.predict(u, np.array(curves[name]))
            np.testing.assert_allclose(pred[..., j], independently, atol=1.e-10)
        np.testing.assert_array_equal(pred[..., 0], pred[..., 2])
        for axis in u.T:
            gap = 0
            for x in axis:
                if x > 0:
                    quiet = max(gap, quiet)
                gap = gap+1 if x == 0 else 0
    assert quiet < 12
    return dict(receipts=n, longest_quiet=quiet)


def run():
    best = json.loads(screen.OUT.read_text())["best"]
    if best is None:
        raise ValueError("Practice motion screen failed")
    w = np.array(best["w"])
    probes = motions(json.loads(fit.FIT.read_text()))
    step = fit.library()
    desk = verify_desk(step)
    plans, env = scenes()
    ones = np.ones((len(plans), 3))
    panels = {}
    for i, key in enumerate(fit.MODES):
        z = (i-1.)*ones
        panels[key] = moves(plans, env, step, probes, w, z, z, ones)
        if i != 1:
            panels[key+"_changed"] = moves(plans, env, step, probes, w, z, -z, ones)
        print(key, process_time(), flush=True)
    panels["intermediate"] = moves(plans, env, step, probes, w, env["timing"],
                                  env["timing"], env["gain"])
    return dict(pins=source.digest(PINS), desk=desk, plans=plans, env=env, probes=probes,
                roles=ROLES, panels=panels)


def dynamics(u):
    """Movement x time x role x axis. Include the return to rest inside each period."""
    speed = np.sqrt((u**2).sum(-1).mean(axis=1))
    jerk = np.sqrt((np.diff(u, n=2, axis=1)**2).sum(-1).mean(axis=1))
    turns, rapid = fit.previous.fit.score.reversals(u)
    return dict(speed=speed*fit.previous.fit.score.SCALE,
                jerk=900.*jerk/np.maximum(1.e-10, speed),
                rapid=rapid.sum(axis=2), turns=turns.sum(axis=2), travel=abs(u).sum((1, 3)))


def measures(d, probes, target):
    def shape(x):
        return np.array(x).transpose(0, 2, 1, 3)
    u, y, forecast = [shape(d[k]) for k in ("u", "y", "forecast")]
    goal = target[:, :, None]
    stats = fit.quality(u, y, goal)
    stats.update(prediction=abs(forecast[:, :5]-y[:, :5]).mean((1, 3)),
                 changed=np.any(u != u[:, :, :1], axis=(1, 3)),
                 writes=np.any(u != u[:, :, :1], axis=3).sum(1))
    q = np.array(d["actual"])
    belief = np.array(d["mass"])
    for t in (0, 5):
        p = belief[:, :, t]
        m = p[..., 2]-p[..., 0]
        chosen = (p+[0., 1.e-12, 0.]).argmax(axis=-1)-1
        stats[f"timing{t}"] = abs(m-q[:, None]).mean(-1)
        stats[f"correct{t}"] = (chosen == np.rint(q)[:, None]).mean(-1)
    ready = shape(d["ready"]["y"])
    stats["rest"] = abs(ready[:, -1]).max(-1)
    issued = np.broadcast_to(probes.transpose(1, 0, 2), ready.shape)
    combined = np.concatenate((ready, y), axis=1)
    for kind, v in (("prep_cmd", issued), ("prep_body", np.diff(ready, axis=1, prepend=0.)),
                    ("total_cmd", np.concatenate((issued, u), axis=1)),
                    ("total_body", np.diff(combined, axis=1, prepend=0.))):
        stats.update({kind+"_"+k: x for k, x in dynamics(v).items()})
    return stats


def comparison(stats, groups):
    result = {}
    i = ROLES.index("learned")
    a = stats["early"]
    hits = a <= 1.+1.e-10
    omitted = np.stack([(a-a[:, i, None])[groups != g].mean(0) for g in np.unique(groups)])
    for j, role in enumerate(ROLES):
        avg = {k: v[:, j].sum() if k.endswith(("rapid", "turns")) or k == "changed"
               else v[:, j].mean() for k, v in stats.items()}
        result[role] = dict(n=len(hits), **avg, hit=hits[:, j].sum(),
                            gained=(hits[:, i] & ~hits[:, j]).sum(),
                            displaced=(~hits[:, i] & hits[:, j]).sum(),
                            better=(a[:, i] < a[:, j]-1.e-9).sum(),
                            worse=(a[:, i] > a[:, j]+1.e-9).sum(), omit=omitted[:, j].min())
    return result


def summarize(data):
    plans, probes = data["plans"], np.array(data["probes"])
    baseline = agent.responses(np.array([r["request"] for r in plans]), fit.library())[..., 1]
    metrics = {k: measures(d, probes, baseline) for k, d in data["panels"].items()}
    selections = dict(matched=fit.MODES, **{k: [k] for k in metrics},
                      changed=["lead_changed", "delay_changed"])
    out = {}
    for label, keys in selections.items():
        out[label] = {}
        for task in ("table", "bounce"):
            mask = np.array([p["task"] == task for p in plans])
            groups = np.tile(np.array([r["cluster"] for r in plans])[mask], len(keys))
            combined = {field: np.concatenate([metrics[k][field][mask] for k in keys])
                        for field in metrics[keys[0]]}
            out[label][task] = comparison(combined, groups)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    record = parser.parse_args().record
    fit.lock(PINS, [__file__, screen.STAMP, screen.OUT, ROOT/"FORECAST.md", source.SOURCE,
                    previous.TABLE, previous.windows.__file__, "scripts/continual/directional_response.py",
                    *FILMS], record)
    data = run()
    raw = source.trial.encode(data)
    if record:
        with TRIAL.open("xb") as f:
            f.write(gzip.compress(raw, compresslevel=5, mtime=0))
    else:
        assert raw == gzip.decompress(TRIAL.read_bytes())
    fit.save(SUMMARY, summarize(data), record)
    print(process_time())


if __name__ == "__main__":
    main()
