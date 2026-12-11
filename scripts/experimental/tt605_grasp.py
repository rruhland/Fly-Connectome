"""Diagnostic only. Audit the physical blade on prior signed approaches. No policy inputs."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

import mujoco as mj
import numpy as np

from . import tt573_expanded_course as archive, tt602_motion as motion
from .tt395_optical_board import BodyMap
from .tt462_streak_witness import court
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path("artifacts/tt605_grasp")
A = archive.A
S = A.S
GAP = .24


def matrix(quat):
    out = np.empty(9)
    mj.mju_quat2Mat(out, np.asarray(quat))
    return out.reshape(3,3)


def blade(a, scratch):
    """Instantaneous free blade and virtual rigid grip, both in world coordinates."""
    m = a.model
    mj.mj_copyData(scratch,m,a.data)
    mj.mj_forward(m,scratch)
    b = m.geom("learner_racket")
    g = m.body("learner_gripper")
    rg = scratch.xmat[g.id].reshape(3,3)
    grip = scratch.xpos[g.id]
    transform = rg@matrix(a._grasp[3:])
    center = grip+rg@a._grasp[:3]+transform@b.pos
    normal = (transform@matrix(b.quat))[:,2]
    twist = np.empty(6)
    mj.mj_objectVelocity(m,scratch,mj.mjtObj.mjOBJ_BODY,g.id,twist,0)
    speed = twist[3:]+np.cross(twist[:3],center-scratch.xipos[g.id])
    rigid = np.r_[center, normal, speed, np.cross(twist[:3],normal)]
    mj.mj_objectVelocity(m,scratch,mj.mjtObj.mjOBJ_GEOM,b.id,twist,0)
    normal = scratch.geom_xmat[b.id].reshape(3,3)[:,2]
    free = np.r_[scratch.geom_xpos[b.id],normal,twist[3:],np.cross(twist[:3],normal)]
    for v in (rigid,free):
        if v[4]<0:
            v[3:6] *= -1
            v[9:] *= -1
    return rigid,free


def collect(a, scratch, mapper, c):
    point = _read(Path(c["origin"]))["points"][c["point"]]
    start = process_time()
    a.launch(point["shot"],card=point["card"])
    a.partner.reset(seed=point["card"]["seed"])
    rows = []
    for j in range(13):
        f = archive.dest(c,j)
        z = _read(f)
        t = z["cut"]["t"]
        prefix = point["actions"][:t]
        assert digest_json(prefix)==z["cut"]["prefix"] and z["target"]["incoming"]==c["arrival"]
        if j==0:
            for u in prefix:
                a.exchange(u,S.MP.FAR_COMMAND)
            state = A.State(a)
        else:
            state.restore(a)
        samples = z["public_suffix"][:36]
        crossings, optical = motion.extract(samples,z["cut"]["prev"],mapper)
        row = dict(j=j,file=_hash(f),public_exit=None if optical is None else optical.tolist(),
                   paid=z["target"]["legal"],features=None,physical_exit=None)
        rows.append(row)
        if GAP not in crossings:
            continue
        tick,_,relative = crossings[GAP]
        events = [e for e in z["events"] if e["time"]*60>=t-1e-7]
        hit = next((e for e in events if e["kind"]=="contact" and e.get("side")==1),None)
        sep = next((e for e in events if e.get("collider")=="learner_racket" and e["kind"]=="separation"),None)
        row.update(lead=hit["time"]*60-tick if hit else None,physical_exit=sep["velocity"] if sep else None)
        if hit and row["lead"]<=1e-7:
            continue
        k = tick-t
        for h in range(k):
            assert np.array_equal(a.joints,samples[h]["q"])
            a.exchange(z["actual_suffix"][h],S.MP.FAR_COMMAND)
        assert np.array_equal(a.joints,samples[k]["q"])
        assert digest_json(a.events)==digest_json(z["events"][:len(a.events)])
        rigid,free = blade(a,scratch)
        # Same estimated pose and finite-difference twist used in TT602.
        estimated = np.r_[np.array(samples[k]["x"][:3])-relative[:3],relative[6:9],relative[12:15],relative[9:12]]
        row.update(tick=tick,features=relative.tolist(),estimated=estimated.tolist(),
                   rigid=rigid.tolist(),free=free.tolist())
    return dict(parent=c["parent_id"],width=c["width"],index=c["index"],rows=rows,cpu=process_time()-start)


def run(part):
    import os
    os.sched_setaffinity(0,{part})
    mapper = BodyMap(motion.BODY)
    ready = _read(S.C.NEAR.source.PLAN)["ready"]
    pins = [_hash(f) for f in (Path(__file__),archive.PLAN,motion.BODY,ROOT/"PROTOCOL.md")]
    with S.C.speed.fast_court(),court(ready) as (a,_),patch.object(S.M.C.core,"draw",A.DRAW):
        scratch = mj.MjData(a.model)
        for c in _read(archive.PLAN)["practice"]:
            if c["lesson"]!="ordinary" or c["index"]%2!=part:
                continue
            f = ROOT/f'grasp-{c["index"]:02}.json.gz'
            if f.exists():
                assert _read(f)["pins"]==pins
                continue
            with S.C.NEAR.local.partner.enabled([]):
                r = collect(a,scratch,mapper,c)
            _write(f,dict(pins=pins,**r))
            print(c["index"],round(r["cpu"],2),flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("part",type=int,choices=(0,1))
    run(ap.parse_args().part)
