"""CL2009. Paired sensor stresses on existing films and newly rendered idle lenses."""
from dataclasses import replace
from math import radians
from time import process_time

import cv2
import numpy as np

from . import roll_desk as observer
from . import descent_reference_panel as bank, descent_reference_score as scoring
from . import ready_orientation_gravity as flow

STRESS = ("original","moving","all","age","both","short","short_moving")
VIEWS = ("same","roll","remount","changed","slant")
SEED = 200951
PILOT = 200903


def perturb(row,residuals,mode):
    samples = list(scoring.rows(row))
    if mode.startswith("short"):
        if row["cue"] is None:
            return []
        samples = [p for p in samples if p.read>=row["cue"]-.100]
    if mode in ("original","short"):
        return samples
    curve = np.asarray(residuals[(row["step"]+row["index"])%8])
    # One observed pattern per offer, time-warped to each 200 ms of motion.
    times = np.linspace(0.,.2,len(curve),endpoint=False)
    rng = np.random.default_rng(2009000+10*row["index"]+row["step"])
    adjusted = []
    for p in samples:
        x,y = [np.interp(p.stamp,times,v,period=.2) for v in curve.T]
        def shift(mark):
            if mark is None or mode=="age" or (mode!="all" and p.stamp<0.):
                return mark
            a,b,r = mark
            return a+x*r,b-y*r,r
        jitter = rng.uniform(0.,.012) if mode in ("age","both") else 0.
        adjusted.append(replace(p,raw=shift(p.raw),spot=shift(p.spot),stamp=p.stamp-jitter))
    return adjusted


def assess(values):
    errors = np.array([v["error"] for v in values])
    seen = [v["error"] for v in values if v["present"]]
    return dict(n=len(values),seen=len(seen),mae=float(np.mean(errors)),
                conditional=float(np.mean(seen)) if seen else None,
                above=int(sum(errors>1.5)),above_seen=sum(x>1.5 for x in seen),
                maximum=float(max(errors)))


def reading(value,target):
    return dict(present=value.present,tilt=float(np.rad2deg(value.tilt)),
                error=float(np.rad2deg(abs(value.tilt-target))))


def motion(records,residuals,mode):
    lessons = []
    methods = ("ordinary","fallback")
    history = {}
    for row in records:
        i = row["index"]
        if row["step"]==0:
            history[i] = {k:[] for k in methods}
        m = history[i]
        record = dict(i=i,j=row["step"],target=float(np.rad2deg(row["tilt"])))
        for key in methods:
            prev = observer.gravity.combine(m[key])
            record[key] = reading(observer.gravity.tilt(row["normal"],prev),row["tilt"])
        samples = perturb(row,residuals,mode)
        updates = observer.completed(samples,row["center"],row["normal"])
        for key,axis in zip(methods,updates,strict=True):
            record[key]["update"] = float(np.rad2deg(axis.roll)) if axis else None
            if axis:
                m[key].append(axis)
        lessons.append(record)
    result = {k:assess([v[k] for v in lessons if v["j"]]) for k in methods}
    for k in methods:
        result[k]["updates"] = sum(v[k]["update"] is not None for v in lessons)
    return dict(scores=result,lessons=lessons)


def blank(p,rig,cfg,seed,code,style,slant):
    """Use the original release renderer and host-side detector."""
    core = bank.sim
    stream = core.cam._Stream(cfg,False,rig,"mjpg",6*int(seed))
    stream.full.background = bank.scene.background(rig.table(),code,style,np.deg2rad(slant))
    initial = core.cam.geometry(core.c.Court(p).start[0])
    return bank.hand._Exposure(stream.full,cfg,None,initial).ready.bgr


def pose(p,angle):
    return bank.sim.c.stationary(p,p[115:118],p[118:121],p[138:141],tilt=angle)


def change(root,index):
    rng = np.random.default_rng(root+index)
    sign = 1 if index%2 else -1
    grip = radians(sign*rng.uniform(1.5,4.))
    delta = radians((1 if index//2%2 else -1)*rng.uniform(4.,9.))
    shift = rng.uniform([- .025,-.026,-.010],[.025,.026,.010])
    aim = rng.uniform([0.,-.03,-.02],[0.,.03,.02])
    scale = rng.uniform(.95,1.05)
    return grip,delta,shift,aim,scale,rng.uniform(.69,.98),int(rng.integers(66,95))


def views(rows,root,source,axes):
    i = rows[0]["index"]
    params,seeds,rig,side,_,style,slant,*_ = bank.setup(source,i)
    room = source+i
    p = pose(params[0],rows[0]["tilt"])
    before = blank(p,rig,side,seeds[0,0],room,style,slant)
    mark = observer.face.detect(before)
    np.testing.assert_array_equal(mark.center,rows[0]["center"])
    np.testing.assert_allclose(mark.normal,rows[0]["normal"],rtol=0.,atol=1.e-12)
    ref = observer.Reference(before,axes["original"])
    tilt,delta,shift,aim,scale,gain,quality = change(root,i)
    moved = replace(rig,angle=rig.angle+delta)
    changed = replace(moved,table_at=tuple(np.add(rig.table_at,shift)),
                      table_aim=tuple(np.add(rig.table_aim,aim)),table_f=rig.table_f*scale)
    new = replace(side,gain=gain,quality=quality)
    for key in VIEWS:
        lens = rig if key=="same" else moved if key=="roll" else changed
        code = room+300 if key=="changed" else room
        rotation = slant+(5. if key=="slant" else 0.)
        after = blank(pose(params[1],tilt),lens,new,root+i,code,style,rotation)
        start = process_time()
        estimate,axis = ref.read(after)
        elapsed = (process_time()-start)*1.e3
        current = observer.face.detect(after)
        optical = flow.camera_shift(before,after,mark,current)
        actual = lens.angle-rig.angle
        prior = axes["original"]
        def transfer(initial,turn):
            if current is None or initial is None or turn is None:
                return observer.face.MISSING
            return observer.gravity.tilt(current.normal,replace(initial,roll=initial.roll+turn))
        turn = axis.roll-prior.roll if axis else None
        values = dict(registered=estimate,flow=transfer(prior,-optical if optical is not None else None),
                      carried=transfer(prior,0.),zero=observer.face.MISSING,
                      noisy=transfer(axes["moving"],turn),short=transfer(axes["short_moving"],turn))
        yield dict(i=i,view=key,target=float(np.rad2deg(tilt)),wall=style,ms=elapsed,
                   gap=float(np.rad2deg(actual)),
                   offset=float(np.rad2deg(turn)) if turn is not None else None,
                   readings={k:reading(v,tilt) for k,v in values.items()})


def prior(rows,residuals,mode):
    axes = []
    for row in rows[:2]:
        samples = perturb(row,residuals,mode)
        ordinary,fallback = observer.completed(samples,row["center"],row["normal"])
        value = ordinary if mode=="original" else fallback
        if value:
            axes.append(value)
    return observer.gravity.combine(axes)


def panel(residuals,pilot=False):
    cv2.setNumThreads(1)
    root,source = (PILOT,bank.PILOT) if pilot else (SEED,bank.SEED)
    rows = [r for r in bank.load("pilot" if pilot else "desk")["rows"] if r["profile"]=="desk"]
    all_views = []
    for i in sorted({r["index"] for r in rows}):
        group = [r for r in rows if r["index"]==i]
        axes = {k:prior(group,residuals,k) for k in ("original","moving","short_moving")}
        all_views.extend(views(group,root,source,axes))
    keys = all_views[0]["readings"].keys()
    scores = {k:{m:assess([r["readings"][m] for r in all_views if r["view"]==k])
                 for m in keys} for k in VIEWS}
    return dict(scores=scores,records=all_views)
