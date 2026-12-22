"""Body 06. Test observer-only grip inference from rendered red outlines."""
import argparse
from contextlib import closing, contextmanager
from dataclasses import asdict, replace
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from scripts.continual.bounce_mount import Mounted, infer, outline
from scripts.continual.bounce_rig import Survey
from scripts.continual.bounce_survey import Lens
from scripts.continual.bounce_wrist import tool
from .control_score import build
from .learner import CL694
from .rig_score import Eyes, capture
from .survey_score import move_cameras
from .wrist_score import encoder

ROOT = Path("artifacts/real_bouncing/body06")
SHAPES = ((152,152,12,0),(150,157,14,0),(152,152,14,0),(150,157,14,30))


@contextmanager
def apparatus(angle, moved):
    from scripts.experimental import tt1060_bounce_world as physics
    from scripts.experimental import tt1061_wrist_bounce as study
    from scripts.experimental import tt19_so101 as body
    delta = np.deg2rad(angle)
    home = list(physics.READY)
    home[4] -= delta
    with patch.object(body,"_BLADE_TWIST",body._BLADE_TWIST+delta), patch.object(
            physics, "READY", tuple(home)), closing(study.WristWorld()) as world:
        if moved:
            move_cameras(physics,world)
        yield world


def collect(world, seed):
    rng = np.random.default_rng(seed)
    data = None
    outlines = []
    for i in range(32):
        world.reset(100*seed+i)
        eyes = Eyes()
        action = rng.uniform(-1,1,5)*.32
        for t in range(12):
            if t%3 == 1:
                frames = capture(world,i+t//3)
                if data is None:
                    data = Survey(frames["left"].shape)
                q = encoder(world)
                mark = outline(frames["left"])
                data.observe(q,None if mark is None else mark[0],*eyes.marks(frames))
                if mark is not None:
                    outlines.append((q,mark[1]))
            if world.step(np.r_[action,0.]):
                break
    return data, outlines


def shape_stress(arm, observations, angle):
    from scripts.experimental.tt1060_bounce_world import CENTER
    eye = CENTER+[-.47,-.49,.64]
    z = (CENTER-eye)/np.linalg.norm(CENTER-eye)
    x = np.cross(z,[0.,0.,1.])
    x /= np.linalg.norm(x)
    lens = Lens(np.array([319.5,239.5]),np.stack((x,np.cross(z,x),z)),eye,530.)
    changed = replace(lens,rotation=Rotation.from_euler("y",.5,degrees=True).as_matrix()@lens.rotation)
    mount = Mounted(arm,angle)
    theta = np.linspace(0,2*np.pi,180,endpoint=False)
    circle = np.column_stack((np.cos(theta),np.sin(theta)))
    rows = []
    for w,h,d,turn in SHAPES:
        contours = []
        for q,_ in observations:
            p,basis = tool(mount,q)
            rot = Rotation.from_euler("z",turn,degrees=True).as_matrix()
            rim = (circle*[w/2000,h/2000]) @ (basis@rot)[:,:2].T
            shell = np.vstack([p+rim+s*d/2000*basis[:,2] for s in (-1,1)])
            pixels = lens.project(shell)
            image = np.zeros((480,640,3),np.uint8)
            cv2.fillConvexPoly(image,cv2.convexHull(np.rint(pixels).astype(np.int32)),(240,0,0))
            mark = outline(image)
            if mark is not None:
                contours.append((q,mark[1]))
        rows.append(dict(shape=[w,h,d,turn], exact=asdict(infer(lens,arm,contours)),
                         shifted=asdict(infer(changed,arm,contours))))
    return rows


def run(dev):
    model = CL694()
    rows = []
    for i, angle in enumerate((0.,35.) if dev else (-40.,-20.,20.,40.)):
        with apparatus(angle,not dev) as world:
            actor,_ = build(model,encoder(world),"reset")
            arm = actor.motor.__self__.player.arm
            data, marks = collect(world,309 if dev else 961+i)
            fitted = data.refine(arm,data.fit(arm))
            grip = infer(fitted.fixed,arm,marks)
            print(angle,grip,flush=True)
            shapes = shape_stress(arm,marks,angle)
            print([(s["exact"]["degrees"],s["shifted"]["degrees"]) for s in shapes],flush=True)
            rows.append(dict(angle=angle,grip=asdict(grip),shapes=shapes))
    path = ROOT/("dev.json" if dev else "test.json")
    path.write_bytes((json.dumps(rows,indent=2,allow_nan=False)+"\n").encode())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev",action="store_true")
    run(parser.parse_args().dev)
