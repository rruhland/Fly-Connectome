"""CL2105. Native serviced prefixes and exact, public reissue of shared commands."""
from copy import deepcopy
from pathlib import Path
import sys
from time import thread_time_ns

import numpy as np

from . import rally_continuation95 as prior, rally_depth105_live as live
from . import new_matches98_native as native, new_matches98_referee as referee
from . import rally_serve88_archive as io
from .rally_continuation95 import job
from .rally_depth105 import ROOT,MODEL

PLAN = ROOT/"PILOT.md"
INTENT = ROOT/"new-matches-lock.json"
MANIFEST = ROOT/"new-matches.json"
ROLES = ("prior","acquired","online","frozen")
STREAM = native.source.Source(2105,192)
STUDENT = live.extend(prior.Controller)


def player(role, practice, weights):
    a = job.player("frozen" if role == "frozen" else "carry",practice)
    if role != "prior":
        a.depth_memory = live.Memory(weights,role == "online")
    return a


def state(a):
    d = job.state(a)
    if hasattr(a,"depth_memory"):
        d["openings"] = [[x.tolist(),amount,win] for x,amount,win in a.depth_memory.lessons]
    return d


def controller(template, models, i):
    a = deepcopy(template, memo={id(x):x for x in [template.player.acquired,
                 template.player.keys, template.player.values, template.player.bank]})
    if hasattr(a, "depth_memory"):
        (((arms,opening),balance),skill)=models
        actor = STUDENT(a,*arms,opening=opening,balance=balance,response="hold",wide_skill=skill)
    else:
        actor = prior.learner(a,models)
    actor.begin((-1,1)[i%2])
    return actor


def resolve(actor, record):
    a = actor.ordinary
    win = record["win"]
    info = dict(wide=actor.first_offer.onset, role_requests=a.requests)
    if hasattr(a,"depth_memory"):
        if record["offered"]:
            actor.depth.outcome(win)
        d = actor.depth
        info.update(risk=d.risk,amount=d.amount,onset=d.onset)
    if record["offered"]:
        a.player.resolve(win)
    info.update(samples=actor.samples,trials=actor.trials,state=state(a))
    return info


def replay(actor, record):
    views = dict(record["samples"])
    for p in record["points"]:
        actor.point()
        for obs, action in zip(p["obs"],p["actions"],strict=True):
            receipt,x,q,ref = obs
            t = actor.ordinary.phase
            u = actor.step(receipt,x,np.array(q),np.array(ref),views.pop(t,None))
            if not np.array_equal(u,action[:5]):
                return False
    assert not views and actor.samples == record["samples"]
    return True


def grade(events):
    sides = [e["side"] for e in events if e["kind"] == "legal_return"]
    assert sides == [(-1)**j for j in range(len(sides))] and len(sides)<=4
    return len(sides) >= 2, len(sides) >= 3, len(sides) == 4


def play(context,capture,actor,serve):
    a, res, env, roi, *_ = context
    camera, rig, stride, lo, hi = res
    attached = job.game.View(actor,capture)
    points = []
    while True:
        card, shot = serve(len(points))
        a.launch(shot,card=card)
        a.partner.reset(seed=card["seed"])
        observer = roi.observer(rig,a.control_dt,False,camera)
        attached.point()
        ref = np.array(native.READY)
        receipt = False
        actions, obs, costs = [], [], []
        count = 0
        for t in range(600):
            q = a.joints.copy()
            _, x, *_ = observer.step(t,camera,q)
            x = x.tolist() if x is not None else None
            started = thread_time_ns()
            u = np.r_[attached.step(receipt,x,q,ref),0.]
            costs.append(thread_time_ns()-started)
            assert np.max(abs(u)) <= .8
            obs.append([receipt,x,q[:5].tolist(),ref[:5].tolist()])
            actions.append(u.tolist())
            ref = np.clip(ref+stride*u,lo,hi)
            first = len(a.events)
            _,_,done,cap,_ = a.exchange(u,env.S.MP.FAR_COMMAND)
            assert not cap
            new = [e["side"] for e in a.events[first:] if e["kind"] == "legal_return"]
            receipt = 1 in new
            count += len(new)
            if done or count >= 4:
                break
        else:
            raise RuntimeError("unresolved service")
        offered, win, answered = grade(a.events)
        placements = deepcopy(a.point_placements())
        points.append(dict(card=card, shot=shot, obs=obs, actions=actions, cost_ns=costs,
                           events=deepcopy(a.events), placements=placements, done=bool(done)))
        assert count == sum(e["kind"]=="legal_return" for e in a.events)
        if offered:
            assert bool(placements["delivered"][0]["near_landed"]) == win
            assert done or answered
            break
        assert done and not actor.ordinary.requests
    return dict(points=points,samples=actor.samples,offered=offered,win=win,answered=answered)


def run_start(env,camera,i,templates,models,serve):
    records, roles = {}, {}
    for key in templates:
        for name, record in records.items():
            actor = controller(templates[key],models,i)
            if replay(actor,record):
                break
        else:
            actor = controller(templates[key],models,i)
            record = play(env,camera,actor,serve)
            name = key
            records[name] = record
            test = controller(templates[key], models, i)
            assert replay(test, record)
            expected = resolve(test,record)
        info = resolve(actor,record)
        if key == name:
            assert info == expected
        if key == "frozen":
            assert info["state"] == state(templates[key])
        roles[key] = dict(record=name,**info)
        templates[key] = actor.ordinary
    return dict(i=i,records=records,roles=roles)


def inputs(locked):
    files = {Path(__file__), MODEL, PLAN, ROOT/"PROTOCOL.md", *(Path(m.__file__) for m in
             (prior, native, native.source, referee, io, io.history, job, job.field, prior.speed))}
    weights = live.load(files)
    io.checked(MODEL, files)
    return files | set(map(Path, locked)), weights


def seal():
    with prior.court("carry") as (_,_,_,locked):
        files,_ = inputs(locked)
    io.save(INTENT,files,recipe=STREAM.recipe(),roles=ROLES)
    io.save(MANIFEST,{INTENT},deck=referee.schedule(STREAM))


def checked(locked):
    files,weights = inputs(locked)
    d = io.checked(INTENT,set())
    assert d["pins"] == io.history.pins(files)
    assert d["recipe"] == STREAM.recipe() and tuple(d["roles"]) == ROLES
    assert io.checked(MANIFEST,set())["deck"] == referee.schedule(STREAM)
    return weights


def path(i):
    return ROOT/f"game-{i//16:02d}.json.gz"


def reissue(templates,models,row):
    for role,info in row["roles"].items():
        record = row["records"][info["record"]]
        actor = controller(templates[role],models,row["i"])
        assert replay(actor,record)
        assert dict(record=info["record"],**resolve(actor,record)) == info
        templates[role] = actor.ordinary


def run():
    with (prior.court("carry") as (_, practice,models,locked),
          prior.pressure.clearance.fast.enabled(), job.field.court(native.READY) as (env,capture),
          job.guard.supported() as missing, prior.speed.enabled(env,capture) as (camera,metrics)):
        weights = checked(locked)
        templates = {k:player(k,practice,weights) for k in ROLES}
        for begin in range(0,STREAM.starts,16):
            dst = path(begin)
            if dst.exists():
                for row in io.checked(dst,set())["rows"]:
                    reissue(templates,models,row)
                continue
            rows = []
            start = job.cpu()
            n = len(missing)
            for i in range(begin,begin+16):
                row = run_start(env,camera,i,templates,models,lambda j:STREAM.serve(i,j))
                rows.append(row)
            io.save(dst,{INTENT,MANIFEST},rows=rows, elapsed=job.cpu()-start, missing=missing[n:])
            print(begin,round(job.cpu(),2),flush=True)


if __name__ == "__main__":
    sys.setrecursionlimit(7800)
    {"seal":seal,"run":run}[sys.argv[1]]()
