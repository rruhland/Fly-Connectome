"""Acquire early continuous joint corrections from actual noncentral misses and optical distance."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np

from . import tt445_optical_footprint as optical
from . import tt449_advantage_field as prior
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read, _write

ROOT=Path("artifacts/tt453_early_reach")
TRAIN=(15627,12235)
MP,L=prior.MP,prior.L


def action(params, observation, joints, ref, base, stride, lo, hi):
    if observation is None or observation[4] >= -.9 or not np.any(params):
        return base
    # Estimate blade position and local motor response from the camera calibration.
    q=np.tile(joints,(6,1))
    q[1:,:5]+=.012*np.eye(5)
    pose=optical.mapper().predict(q)[:,:3]
    jac=(pose[1:]-pose[0]).T/.012
    horizontal=observation[0]-pose[0,0]
    height=observation[2]-pose[0,2]
    # Lateral pursuit can begin well before the near side. Reduce the vertical
    # correction while the ball is still high on the far side of its bounce.
    arrival=np.clip((-observation[1]-.55)/.7,0,1)
    task=np.array([params[0]*horizontal+params[1]*observation[3]*.12,0.,
                   params[2]*height*arrival])
    velocity=jac.T@np.linalg.solve(jac@jac.T+.035*np.eye(3),task)
    u=base.copy()
    u[:5]+=np.clip(velocity,-.72,.72)
    u[2:4]+=arrival*params[3:5]
    return np.clip((np.clip(ref+np.clip(u,-.8,.8)*stride,lo,hi)-ref)/stride,-.8,.8)


def point(arena,res,card,source,params,full=False):
    camera,rig,stride,lo,hi=res
    arena.launch(source["shot"],card=card)
    arena.partner.reset(seed=card["seed"])
    eye=MP.Vision(rig,arena.control_dt,raw=True)
    eye.eye=MP.LearnedOptics(eye.eye,prior.G.COURSE.OPTIC)
    actor=prior.A.lesson.Carried(prior.BASE)
    actor.begin()
    ref=actor.home.copy()
    tape=[]; frames=[]; opening=True
    for tick in range(arena.max_steps):
        q=arena.joints.copy()
        x=MP.observed(eye,tick,camera.capture() if tick%2==0 else None,q)
        base=actor.command(x,q,ref,stride,lo,hi)[0]
        u=action(params,x,q,ref,base,stride,lo,hi)
        if opening and x is not None and x[1]<-1.05 and x[4]<-.6:
            frames.append((tick,x[:3].copy(),q))
        tape.append(u.tolist())
        ref=np.clip(ref+u*stride,lo,hi)
        outcome=arena.exchange(u,MP.FAR_COMMAND)
        if any(e["kind"]=="legal_return" and e["side"]==1 for e in outcome[-1]["events"]) and arena.rival_returns>=1:
            opening=False
        if outcome[2] or outcome[3] or (not full and arena.rival_returns>=2):
            break
    delivered=arena.point_placements()["delivered"]
    landed=bool(delivered and delivered[0]["near_landed"])
    distance=None
    if frames:
        times,xyz,q=zip(*frames,strict=True)
        relative=np.array(xyz)-optical.mapper().predict(np.array(q))[:,:3]
        distance=float(np.linalg.norm(relative,axis=1).min())
        if len(frames)>1:
            diff=np.diff(relative,axis=0)
            valid=np.diff(times)<=3
            w=np.clip(-np.sum(relative[:-1]*diff,axis=1)/np.maximum(1e-12,np.sum(diff*diff,axis=1)),0,1)
            if valid.any():distance=min(distance,float(np.min(np.linalg.norm((relative[:-1]+w[:,None]*diff)[valid],axis=1))))
    row=dict(params=params.tolist(),landed=landed,powered=bool(landed and len(delivered)>1),
             optical_miss_m=distance,opening=prior.arrival(arena.events,delivered[0]) if delivered else None,
             near_touch_audit=bool(delivered and delivered[0]["near_contact"]),
             own=sum(bool(o["near_landed"]) for o in delivered),far=len(delivered),
             actions=digest_json(tape),events=digest_json(arena.events),ticks=len(tape))
    if full:
        row.update(tape=tape,full_events=arena.events.copy(),placements=arena.point_placements())
    return row


def rank(row):
    return (int(row["powered"]),int(row["landed"]),-float(row["optical_miss_m"] if row["optical_miss_m"] is not None else 2.))


def acquire(release):
    ROOT.mkdir(exist_ok=True)
    data=_read(prior.ROOT/"development/entry.json.gz")
    card,source=next((c,r) for c,r in zip(data["cards"],data["rows"],strict=True) if c["id"]==release)
    expected=prior.arrival(source["events"],source["placements"]["delivered"][0])
    path=ROOT/f"practice-{release}.json"
    rows=_read(path)["rows"] if path.exists() else []
    rng=np.random.default_rng([4531203,release])
    candidates=[np.zeros(5)]
    for sign in (1,-1):
        candidates.extend([np.array([sign*g,.0,0,0,0]) for g in (1.4,3.5)])
    scales=np.array([2.8,2.4,1.6,.42,.42])
    candidates += [rng.uniform(-1,1,5)*scales+np.array([1.3,0,0,0,0]) for _ in range(14)]
    with (L.coach(L.draw,Counter()),L.h.old.base.native.driver.enabled(),MP.centered(data["ready"]),
          closing(L.OP.arena()) as arena):
        res=MP.resources(arena)
        with closing(res[0]):
            for i in range(31):
                if i==19:
                    elite=sorted(rows[:19],key=rank,reverse=True)[:3]
                    candidates.extend(np.asarray(elite[j%3]["params"])+rng.normal(size=5)*scales*.46 for j in range(12))
                if i < len(rows):
                    if not np.allclose(candidates[i],rows[i]["params"]):raise ValueError("Changed branch order")
                    continue
                row=point(arena,res,card,source,candidates[i])
                if i==0 and (row["actions"]!=digest_json(source["actions"]) or row["events"]!=digest_json(source["events"])):
                    raise ValueError("Zero correction did not reproduce archived incumbent")
                if row["opening"]!=expected:raise ValueError("Different physical training arrival")
                rows.append(row);_write(path,dict(release=release,rows=rows))
                print(release,i,row["landed"],row["powered"],row["optical_miss_m"],flush=True)
            best=max(rows,key=rank)
            full=point(arena,res,card,source,np.array(best["params"]),full=True)
            if full["powered"]!=best["powered"] or full["opening"]!=expected:
                raise ValueError("Acquired feedback did not reproduce the same native opening")
            _write(ROOT/f"acquired-{release}.json.gz",full)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("release",type=int,choices=TRAIN)
    acquire(parser.parse_args().release)
