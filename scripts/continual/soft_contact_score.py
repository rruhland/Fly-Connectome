"""CL1959. Matched public sensory feedback and after-expiry reissues."""
import gzip
import json
from hashlib import sha256
from pathlib import Path
from time import process_time

import numpy as np

from . import field_rates_score as a, field_court as c, field_drops as d, field_rates as rates
from . import soft_contact as m, soft_contact_train as t

ROOT = t.ROOT


def check(commands, active):
    v = np.diff(commands,axis=1,prepend=0.)
    assert not v[~active].any()
    assert not commands[:, :, [0,4]].any()
    assert np.max(np.abs(commands))<=34 and np.max(np.abs(v))<=8
    dv = np.diff(v,axis=1,prepend=0.)
    assert np.max(np.abs(dv[active]),initial=0.)<=4


def audit(drops, dense, cmd, active):
    check(cmd, active)
    world = c.Court(drops.params)
    nominal = world.advance(cmd)
    np.testing.assert_array_equal(nominal[:, :, c.Q], dense[:, :, -1, c.Q])
    after = world.advance(np.repeat(cmd[:, -1:], 15, axis=1))
    rows = a.measured(dense, cmd, active, after)
    q = np.concatenate([nominal[:, :, c.Q], after[:, :, c.Q]], axis=1)
    for i, row in enumerate(rows):
        start = max(0,row["end"]-1)
        path = q[i,start:start+16]
        travel = np.abs(np.diff(path,axis=0)).sum(axis=0)
        over = travel - abs(path[-1]-path[0])
        row["coast_by_axis"] = travel.tolist()
        row["excess"] = float(over.sum())
        row["last_reference"] = cmd[i,-1].astype(int).tolist()
        row["command"] = cmd[i].astype(int).tolist()
    return rows


def matched(base, current):
    if len(base)!=len(current):
        raise ValueError("Unmatched panel")
    paired = {}
    for key in ("power", "strict"):
        u, v = (np.array([r[key] for r in rows]) for rows in (base,current))
        paired[key] = [dict(gain=int(np.sum((u<k)&(v>=k))),
                            loss=int(np.sum((u>=k)&(v<k)))) for k in (1,2,3,4,8)]
    same_speed = [(b,r) for b,r in zip(base,current) if b["measured"][0]>0. and
                  .9<=r["measured"][0]/b["measured"][0]<=1.1]
    if same_speed:
        paired["speed_window"] = [
            {k:np.mean([r[k] for r in subset],axis=0).tolist()
             for k in ("issued","measured","coast")} for subset in zip(*same_speed)]
    paired["n_speed"] = len(same_speed)
    return paired


def summary(rows):
    out = a.summary(rows)
    if "registered" in rows[0]:
        out["registered"] = sum(int(r["registered"]) for r in rows)
        out["late"] = sum(int(r["active"] and len(r["hits"]) and r["hits"][0][3]<r["start"]/30.) for r in rows)
    out["max_coast"] = max(r["coast"] for r in rows)
    out["peak_end"] = max(np.max(np.abs(r["command"][-1])) for r in rows).item()
    out["last_norm"] = float(np.mean([np.linalg.norm(r["command"][-1]) for r in rows]))
    if "excess" in rows[0]:
        out["coast_by_axis"] = np.mean([r["coast_by_axis"] for r in rows],axis=0).tolist()
        out["excess"] = float(np.mean([r["excess"] for r in rows]))
    return out


def write(name, rows, cpu, extra=()):
    scores = {}
    for group, players in rows.items():
        scores[group] = {}
        for key, series in players.items():
            stats = scores[group][key] = summary(series)
            stats["vs_desk"] = matched(players["desk"],series)
    paths = [Path(__file__), Path(m.__file__), Path(t.__file__), Path(a.__file__),
             Path(c.__file__), Path(d.__file__), Path(rates.__file__), Path(t.train.__file__),
             c.CPP, c.CPP.with_name("sliding_impact.inc"), c.CPP.with_name("fast_impact.cpp"),
             *a.MOTORS.values(), d.OLD, d.CURVES, ROOT/"PROTOCOL.md", ROOT/"COMPARE.md",
             *ROOT.glob("*.npz"), *extra]
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in paths}
    out = dict(summary=scores, rows=rows, cpu=cpu, pins=pins)
    with (ROOT/f"{name}.json.gz").open("xb") as f:
        f.write(gzip.compress(json.dumps(out,allow_nan=False).encode(),mtime=0))


def panels():
    for i, group in enumerate(a.TYPES):
        yield "prior_"+group, d.draw(np.random.default_rng(195670+i),192,60,group)
    for i, (group,n) in enumerate([("desk",512), ("soft",256), ("changed",256)]):
        rng = np.random.default_rng(195950+i)
        x = d.draw(rng, n, 60, "desk" if group=="changed" else group)
        if group=="changed":
            # Smooth the sparse measured knots with a delayed contribution.
            p = x.params
            for start, width in ((31,9),(144,8),(168,8)):
                u = p[:,start:start+3*width].reshape(n,3,width)
                lag = np.pad(u[:,:,:-1],((0,0),(0,0),(1,0)))
                u[:,:,:8] = .65*u[:,:,:8]+.35*lag[:,:,:8]
            p[:,106] = 0.  # No assumed historical shoulder wave.
            x.delay[:] = rng.integers(31,60,n)
            x.errors[:] *= 1.25
            x.errors[rng.random(x.errors.shape)<.035] = np.nan
        yield group, x


def fit_control():
    data = t.fit(195908,epochs=160,count=48,size=28,sigma=1.45,steps=30,reserve=True,history=False)
    with (ROOT/"no-history.npz").open("xb") as f:
        np.savez_compressed(f,**data)


def player(role,n=1):
    prior = np.load(t.PARENT)["weights"]
    def load(i):
        return np.load(ROOT/f"motor-{i}.npz")["weights"]
    if role in a.MOTORS:
        return m.Motor(m.inherit(np.load(a.MOTORS[role])["weights"]),n,history=False)
    if role in ("full","instant","wrong"):
        from . import soft_contact_choice as chooser
        with np.load(ROOT/f"choice-{role}.npz") as data:
            trees = chooser.Trees(**data)
        return chooser.Choice(prior,[load(i) for i in (195906,195908,195909)],trees,n)
    if role == "weak":
        return m.Motor(load(195911), n)
    if role == "rise":
        return m.Residual(load(195906),n,history=True,parent=prior)
    if role == "deferred":
        return m.Deferred(load(195909),n,history=True,parent=prior)
    if role in ("reserve","refit","removed"):
        w = np.load(ROOT/"no-history.npz")["weights"] if role=="refit" else load(195908)
        return m.Reserve(w,n,history=role=="reserve",parent=prior)
    raise ValueError(role)


def run(drops,role):
    n,total = drops.errors.shape
    policy = player(role,n)
    world = c.Court(drops.params)
    camera = d.Side(drops,world.start)
    sample = world.start
    cmd = np.zeros((n,total,5))
    old = np.zeros((n,3))
    rate,ref = old.copy(),old.copy()
    live = np.zeros((n,total),dtype=bool)
    dense = np.empty((n,total,22,26))
    for j in range(total):
        gap,speed,active = camera.read(j)
        live[:,j] = active
        q = np.rint(sample[:,2:5])
        rate = policy.step(ref,rate,q,q-old,gap,speed,active)
        old = q
        ref = ref + rate
        cmd[:,j,1:4] = ref
        dense[:,j] = world.step(cmd[:,j],dense=True)
        camera.record(dense[:,j])
        sample = dense[:,j,-1]
    rows = audit(drops,dense,cmd,live)
    if hasattr(policy,"choice"):
        for item,which in zip(rows,policy.choice):
            item["chosen"] = int(which)
    return rows


def run_all():
    from . import soft_contact_choice as chooser, soft_contact_choice_fit as fit
    started = process_time()
    series = {}
    for panel,x in panels():
        series[panel] = {}
        roles = ["desk","broad","quick","rise","reserve","deferred","full","weak"]
        if panel in ("prior_desk","desk","soft","changed"):
            roles.extend(["removed","refit","instant","wrong"])
        for role in roles:
            rows = series[panel][role] = run(x,role)
            s = summary(rows)
            print(panel,role,s["armed"],s["runs"],s["strict"],round(s["coast"],2),flush=True)
        # Exact closed-loop selection should reproduce a fully reissued arm
        # because only the first proposal difference can trigger the choice.
        for role in ("full","instant","wrong"):
            for j,r in enumerate(series[panel].get(role,[])):
                chosen = ["desk","rise","reserve","deferred"][max(0,r["chosen"])]
                fixed = series[panel][chosen][j]
                assert (r["command"],r["hits"])==(fixed["command"],fixed["hits"])
    write("results",series,process_time()-started,[Path(chooser.__file__),Path(fit.__file__)])


if __name__=="__main__":
    run_all()
