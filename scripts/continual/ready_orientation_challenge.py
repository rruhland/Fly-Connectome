"""CL1994. Held installations, matched motion and exact ambiguity comparisons."""
from dataclasses import replace
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import ready_orientation_scene as sim, ready_orientation_gravity as vision
from . import ready_orientation as read, ready_orientation_rim as rim
from . import ready_orientation_pairs as change
from . import ready_orientation_practice as practice
from .ready_orientation_pilot import small

SEED = 199456
N = 28
ANGLES = (-4., 0., 4.)
STILL = ("level","texture","upright","housing","slant","thickness","attached")
MOVING = ("quiet","slip","side_roll","wrist_pitch","bumped","cancel","remount","attached")
SUPPORT = Path("artifacts/cl807_scene_ready")


def fingerprint(image):
    return sha256(image).hexdigest()


def value(angle,sigma=.007):
    return read.Reading(float(angle),sigma,True) if angle is not None else read.MISSING


def observed(pair):
    """Calculate the public features without the setup or outcome label."""
    marks = [vision.inspect(bgr) for bgr in pair]
    a,v,left = marks[0]
    b,w,right = marks[1]
    tuned,focal = rim.calibrated(pair[1],w)
    return a,b,left,tuned,dict(
        raw=small(value(a.raw if a else None)),one=small(value(read.bearing(a))),
        side=small(left),wrist=small(right),rim=small(tuned),
        pair=small(vision.pair(left,tuned)),raw_pair=small(vision.pair(left,right)),
        focal=focal, side_visible=a is not None, wrist_visible=b is not None,
        side_lines=v.count if v else 0,wrist_lines=w.count if w else 0,
        hashes=[fingerprint(image) for image in pair])


def body_overlay(body,seed):
    """CL829 body at nominal Ready with varied placement, jaw, tone and shade."""
    rng = np.random.default_rng(seed)
    shift = tuple(rng.uniform([-.006,-.015,-.006],[.006,.015,.006]))
    jaw = rng.uniform(-.135,.158)
    dark = rng.uniform(23.,66.)
    bright = rng.uniform(145.,234.)
    def draw(wall,lens):
        ids,seen = body.render(lens,jaw,shift)
        wall[seen] = np.where(body.dark[ids[seen],None],dark,bright)
        return wall
    return draw


def setup(i, permutation=0):
    rng = np.random.default_rng(SEED+1000*i+permutation)
    seed = int(rng.integers(1100000,1900000))
    return sim.draw(seed,2000+i,wide=True)


def stationary(body,i,kind,angle):
    scene = setup(i)
    thickness = .012 if kind!="thickness" else (.009 if i%2 else .015)
    slant = np.deg2rad(4.*(1 if i%2 else -1)) if kind=="slant" else 0.
    style = "texture" if kind in ("level","texture") else "office"
    if kind=="level":
        scene = replace(scene,side=0.)
    options = dict(slant=slant,thickness=thickness,
                   attached="blade" if kind=="attached" else "grip")
    if kind=="housing":
        options["arm_pixels"] = body_overlay(body,scene.seed+120)
    images = sim.render(scene,np.deg2rad(angle),style,**options)
    obs = observed(images)[-1]
    return dict(index=i,case=kind,true=angle,observed=obs,
                roll=np.rad2deg(scene.side), nominal_f=scene.rig.wrist_f)


def poses():
    """Reuse only supported final states of 44 earlier preparations."""
    manifest = json.loads((SUPPORT/"results.json").read_text())["hashes"]
    for g in range(4):
        path = SUPPORT/f"bank-{g}.json.gz"
        data = path.read_bytes()
        assert sha256(data).hexdigest()==manifest[str(path)]
        for j,row in enumerate(json.loads(gzip.decompress(data))):
            prep = row["prefix"]["prep"][-1]
            sample = prep["steps"][-1]
            center = tuple(sample[2:5])
            rotation = practice.task.cam._rotation(np.array(sample[5:8]))
            angle = float(np.deg2rad(sum(prep["measured"][1:4])))
            yield 11*g+j,sim.Arm(center,rotation),angle,np.deg2rad(row["angle"])


def moved(i,arm,encoder,initial,case):
    """Paired before and after exposures. The new tilt is unknown to the reader."""
    start = setup(i,7)
    end = replace(start,seed=start.seed+3200)
    sign = 1 if i%2 else -1
    change_angle = np.deg2rad(3.*sign) if case not in ("quiet","bumped") else 0.
    if case in ("side_roll","bumped","cancel"):
        # Rotation in the cancellation case counteracts the change of tool angle.
        d = change_angle if case=="cancel" else np.deg2rad(-4.*sign)
        end = replace(end,side=start.side+d)
    if case in ("wrist_pitch","bumped","cancel"):
        d = -change_angle if case=="cancel" else np.deg2rad(4.*sign)
        x,y,z = end.rig.wrist_aim
        aim = (x,y,y*np.tan(np.arctan(z/y)+d))
        end = replace(end,rig=replace(end.rig,wrist_aim=tuple(aim)))
    if case=="remount":
        end = setup(i,13)
    mode = "blade" if case=="attached" else "grip"
    style = "office" if i%4<2 else "texture"
    before = sim.render(start,initial,style,attached=mode)
    after = sim.render(end,initial+change_angle,style,arm=arm,attached=mode)
    a,b,left,_,p = observed(before)
    c,d,new,_,q = observed(after)
    simple,registered = change.side_changes(before[0],after[0],a,c,encoder)
    wr = change.wrist_change(b,d)
    merged = vision.pair(registered,wr)
    predictions = dict(plain=small(simple),registered=small(registered),wrist=small(wr),
                       paired=small(merged),upright=small(change.change(left,new,encoder)))
    estimates = dict(unanchored=small(wr),from_side=small(change.resolve(left,wr)),
                     from_pair=small(change.resolve(left,merged)),initial=small(left),
                     current=small(value(new.tilt-encoder,new.sigma) if new.present else read.MISSING))
    return dict(index=i,case=case,style=style,true=np.rad2deg(change_angle),
                true_grip=np.rad2deg(initial+change_angle),
                encoder=np.rad2deg(encoder),shift_mm=1000.*np.linalg.norm(arm.center),
                change=predictions,absolute=estimates,before=p["hashes"],after=q["hashes"])


def indistinguishable(i):
    """Two views, different unknown lens installations and a tilted background."""
    scene = replace(setup(i,19),pivot=0.)
    a = np.deg2rad(-2.5)
    b = np.deg2rad(2.5)
    turn = sim.pitch(b-a)
    lenses,start = sim.geometry(scene,a)
    _,end = sim.geometry(scene,b)
    def rotated(lens):
        return replace(lens,eye=turn@lens.eye,axes=lens.axes@turn.T)
    clean = [sim.image(scene,l,start,"office") for l in lenses]
    other = [sim.image(scene,rotated(l),end,"office",b-a) for l in lenses]
    differences = [int(np.sum(np.any(x!=y,axis=2))) for x,y in zip(clean,other)]
    return dict(index=i,changes=differences,first=observed(clean)[-1],second=observed(other)[-1])


def spin():
    """Same optics, differing free rotation and passive contacts in CL1953."""
    params = practice.task.d.draw(np.random.default_rng(SEED+77),12,60,"desk").params
    court = practice.task.c
    rows = []
    for i,p in enumerate(params):
        for speed in (-25.,0.,25.):
            q = court.stationary(p,p[115:118],p[118:121],(speed,0.,0.),tilt=0.)
            ready = practice.empty(q,SEED+i,SEED+100+i,True)
            mark = read.detect(ready.bgr)
            unpowered = court.Court(q).advance(np.zeros((1,30,5)),dense=True)[0].reshape(-1,26)
            times = np.where(unpowered[:,court.CLOSING]>0.)[0]
            drift = None
            if len(times)>=2:
                pos = (unpowered[:,court.BALL]-unpowered[:,court.FACE])[:,1]
                drift = 1000.*(pos[times[1]]-pos[times[0]])
            rows.append(dict(index=i,spin=speed,hash=fingerprint(ready.bgr),
                             nominal=small(value(read.bearing(mark))),drift_mm=drift))
    return rows


def run(mode):
    import cv2
    cv2.setNumThreads(1)
    t0 = process_time()
    rows = []
    if mode=="static":
        from .gripper_reference import Body
        body = Body()
        try:
            for i in range(N):
                for kind in STILL:
                    for angle in ANGLES:
                        rows.append(stationary(body,i,kind,angle))
                print(i,len(rows),round(process_time()-t0,2),flush=True)
        finally:
            body.close()
    elif mode=="moving":
        for args in poses():
            for case in MOVING:
                rows.append(moved(*args,case))
            print(args[0],len(rows),round(process_time()-t0,2),flush=True)
    elif mode=="ambiguity":
        rows = [indistinguishable(i) for i in range(8)]
        practice.save(mode,dict(rows=rows,spin=spin(),cpu=process_time()-t0))
        return
    else:
        raise ValueError(mode)
    practice.save(mode,dict(rows=rows,cpu=process_time()-t0))


if __name__=="__main__":
    import sys
    run(sys.argv[1])
