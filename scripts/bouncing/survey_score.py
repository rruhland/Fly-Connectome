"""Vision 03. Motor probes and held-out stereo evaluation in TT1060 only."""
from contextlib import closing
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from .control_score import build, play, panel_scores, PANELS
from .learner import CL694
from scripts.continual.bounce_body import UNIT
from scripts.continual.bounce_survey import Lens, blade, intersect

ROOT = Path("artifacts/real_bouncing/vision03")
NAMES = ("left","right")


def images(frames, changed):
    for name,angle,scale in zip(NAMES,(21.,-16.),(.94,1.07)):
        rgb = frames[name]
        if changed:
            h,w = rgb.shape[:2]
            mat = cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2),angle,scale)
            rgb = cv2.warpAffine(rgb,mat,(w,h))
        yield rgb


def probe(world, arm, changed):
    rng = np.random.default_rng(309)
    xyz, uv, records = [], [], []
    for i in range(32):
        world.reset(30900+i)
        direction = rng.uniform(-1,1,5)
        action = direction*.32
        for t in range(12):
            # The response, not the target, supplies the pose correspondence.
            if t in (4,8,11):
                q = np.rint(world.arena.joints[:5]/UNIT)*UNIT
                pair = list(images(world.rgb(),changed))
                centers = [blade(im) for im in pair]
                if all(v is not None for v in centers):
                    pose = arm.pose(q)[0]
                    xyz.append(pose[:3]+.006*pose[3:])
                    uv.append(centers)
                    records.append((i,t,q.tolist(),action.tolist()))
            if world.step(np.r_[action,0.]):
                break
    return np.array(xyz),np.array(uv),pair[0].shape,records


def fit(data, condition):
    xyz, uv, shape, records = data
    if condition=="few":
        n = sum(row[0]<8 for row in records)
        xyz,uv = xyz[:n],uv[:n]
    if condition=="wrong":
        xyz = np.roll(xyz,4,axis=0)
    return [Lens.fit(xyz,x,shape) for x in uv.transpose(1,0,2)]


def sensor(lenses, changed, detector):
    def measure(frames, _):
        balls = [detector(im) for im in images(frames,changed)]
        if any(b is None or b.clipped or b.area<12 for b in balls):
            return None
        return intersect(lenses,[b.center for b in balls])
    return measure


def move_cameras(physics, world):
    # Evaluator setup only. Relocate and re-aim both actual render cameras.
    for name, x, y, z, fovy in (("left",-.36,-1.58,1.76,43.),
                               ("right",.70,-1.24,1.51,36.)):
        camera = world.arena.model.camera(physics.CAMERAS[name][0])
        camera.pos[:] = (x,y,z)
        camera.fovy[0] = fovy
        axes = physics._camera_axes(camera.pos,physics.CENTER+(0.,0.,.125))
        physics.mujoco.mju_mat2Quat(camera.quat,np.ascontiguousarray(axes).ravel())
    world._lenses = physics.Rig.from_arena(world.arena).fixed


def grade(world, physics, sensors, center, seeds):
    reference = []
    diffs = {k:[] for k in sensors}
    for seed in seeds:
        world.reset(seed)
        rng = np.random.default_rng(seed)
        for t in range(32):
            if t%2:
                frames = world.rgb()
                target = physics.triangulate(frames,world._lenses)
                if target is not None:
                    reference.append(np.linalg.norm(target-center))
                    for key, detect in sensors.items():
                        value = detect(frames,None)
                        if value is not None:
                            diffs[key].append(np.linalg.norm(target-value))
            if world.step(np.r_[rng.uniform(-.05,.05,5),0.]):
                break
    def metric(e):
        return dict(n=len(e),mm=(np.percentile(e,[50,90])*1000).tolist() if e else None)
    return dict(stationary=metric(reference),**{k:metric(d) for k,d in diffs.items()})


def run(model, panel, changed=False):
    from scripts.experimental import tt1060_bounce_world as physics
    from scripts.experimental.tt29_vision import ball_pixels
    seed, cfg = PANELS[panel]
    seeds = range(seed,seed+4)
    with closing(physics.BounceWorld(physics=cfg)) as world, patch.object(
            physics,"native_ball_pixels",ball_pixels):
        actor, _ = build(model,world.arena.joints[:5],"reset")
        arm = actor.motor.__self__.player.arm
        anchor = arm.pose(world.arena.joints[:5])[0]
        sensors = {}
        failed = []
        if changed:
            old = fit(probe(world,arm,False),"all")
            sensors["stale"] = sensor(old,True,ball_pixels)
            move_cameras(physics,world)
        data = probe(world,arm,changed)
        print("Probes",len(data[-1]),flush=True)
        for k in ("all","few","wrong"):
            try:
                lenses = fit(data,k)
            except ValueError:
                if k=="all":
                    raise
                failed.append(k)
                continue
            print(k, [round(l.focal,1) for l in lenses], flush=True)
            sensors[k] = sensor(lenses,changed,ball_pixels)
        quality = grade(world, physics,sensors,anchor[:3]+.026*anchor[3:],seeds)
        print(quality,flush=True)
        rows = []
        for i in seeds:
            result,_ = play(world,model,i,"goal",sensors["all"])
            rows.append(dict(seed=i,roles=dict(reset=result)))
            print(i,result["score"],result["end"],flush=True)
        summary = panel_scores(rows)["reset"]
        summary.pop("delta")
        report = dict(panel=panel,changed=changed,n=len(data[-1]),comparison=quality,
                      fit_failed=failed,score=summary,
                      goal=[dict(seed=r["seed"],**r["roles"]["reset"]) for r in rows])
        name = panel+("_changed" if changed else "")
        (ROOT/f"{name}.json").write_bytes((json.dumps(report,indent=2,allow_nan=False)+"\n").encode())


if __name__=="__main__":
    import sys
    run(CL694(),sys.argv[1],"--changed" in sys.argv)
