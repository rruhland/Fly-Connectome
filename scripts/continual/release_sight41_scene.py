"""CL2041. Native paired stationary renders, withheld geometry and truth."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np

from . import release_sight41 as public, desk_transfer37_support as old
from . import support_arc_retreat as retreat
from .lateral_memory32_trial import archive
from .desk_transfer37_support import experiment as setup, IMAGES as render, review

ROOT = Path("artifacts/cl2041_release_sight")
SEEDS = dict(develop=204100,original=setup.SEED,shift=204140)
POSITIVE = ("drop","oblique","near")
VISIBLE = ("still","carry","copy","shelf","rear","contact")
STAGES = dict(develop=(*POSITIVE,*VISIBLE[1:]),original=old.CASES,shift=(*POSITIVE,*VISIBLE,"line"))
N = 12


class Rounded(render.Hand):
    """Simulated test silhouettes. No exposure labels are passed to the detector."""
    def __init__(self,center,seed,kind,shift):
        case = dict(near="drop",contact="line").get(kind,kind)
        super().__init__(center,seed,case)
        self.kind,self.shift = kind,shift
        rng = np.random.default_rng(seed+101)
        yaw = rng.uniform(-.52,.52) if kind!="oblique" else rng.choice((-1.,1.))*1.14
        if shift:
            yaw = rng.choice((-1.,1.))*rng.uniform(.64,1.00)
            if kind=="oblique":
                yaw = rng.choice((-1.,1.))*rng.uniform(1.19,1.49)
                self.open_speed,self.lift = .06,1.35
            self.color = ((65,108,158),(126,154,185),(85,92,114))[seed%3]
            self.radius = rng.uniform(.009,.012)
        self.axis = np.array([np.sin(yaw),np.cos(yaw),0.])
        self.gap = rng.uniform(.010,.019) if shift else rng.uniform(.016,.024)
        self.approach = np.array([-np.cos(yaw),np.sin(yaw),0.])

    def scene(self,t,frame):
        ball,shapes = super().scene(t,frame)
        if self.shift:
            # Bend the upper digit in a different direction. Keep rounded ends.
            upper = []
            for k,(a,b,r) in enumerate(shapes[:2]):
                mid = a+.45*(b-a)+.013*self.approach
                upper.extend([(a,mid,r),(mid,b,r*.94)])
            shapes = upper+shapes[2:]
        if self.kind in ("near","contact"):
            # Two rounded nearby fingers on the other horizontal axis.
            # The pad touches one hemisphere only on the carried trajectory.
            for sign in (-1.,1.):
                radius = .009
                gap = 0. if self.kind=="contact" and sign>0 else self.gap
                direction = self.approach*sign
                tip = ball+direction*(.020+radius+gap)
                shapes.append((tip,tip+direction*.052+np.array([.0,.0,.007]),radius))
        return ball,shapes


class View(render.Render):
    def __init__(self,pair,seed,kind,shift):
        super().__init__(pair,seed,"line" if kind=="contact" else kind)
        self.kind,self.shift = kind,shift

    def step(self,samples):
        if self.images is None:
            initial = render.cam.geometry(np.atleast_2d(samples)[0])
            for sensor in self.pair._streams:
                hand = Rounded(initial.ball,self.seed,self.kind,self.shift)
                if self.shift:
                    base = sensor.full.background.copy()
                    h,w = base.shape[:2]
                    yy,xx = np.ogrid[:h,:w]
                    tint = 10.*np.cos(xx/43.)+14.*np.sin(yy/55.)+11.*((xx+2*yy)%97<22)
                    sensor.full.background = np.clip(base+tint[...,None]+[-15,4,-8],0,255).astype(np.uint8)
                sensor.full = render._Exposure(sensor.full,sensor.cfg,hand,initial)
            self.images = False
        return super().step(samples)


def view(stage,i,case):
    if stage=="original":
        return setup.sensor(i,0,"mjpg",case)
    # B on changed views alters both placement and exposure timing.
    j = 2 if stage=="shift" else 0
    with patch.object(setup,"SEED",SEEDS[stage]):
        pair = setup.sensor(i,j,"mjpg","drop").pair
    seed = (SEEDS[stage]+i)*100+j
    return View(pair,seed,case,stage=="shift")


def passive(stage,i,case,p,law):
    sensor = view(stage,i,case)
    watcher = public.Observer()
    gate = public.arc.Gate()
    arm = setup.delivery.sim.Court(p,law)
    samples = arm.start
    hits = []
    sequence = []
    for j in range(review.READS):
        f = sensor.step(samples)
        now = float(samples[-1,0])
        start = process_time()
        evidence = watcher.read(now,sensor.blade,f,sensor.images)
        duration = process_time()-start
        _,flags,info = gate.read(now,sensor.blade,f,sensor.images)
        assert flags["paired"]==evidence["paired"]
        flags["withdraw"] = flags["arc"] and retreat.withdrew(info["side"],info["wrist"],
                                                               info["initial_side"],info["initial_wrist"])
        row = dict(time=now,frames=[asdict(v) for v in f],blade=sensor.blade,
                   hashes=review._digest(sensor.images),flags=flags,evidence=evidence,ms=duration*1000.)
        sequence.append(row)
        samples = arm.step(np.zeros((1,5)),dense=True)[0]
        hits.extend(samples[samples[:,setup.c.CLOSING]>0.,0].tolist())
    # The arm's own underlying free ball is a deadline reference only for negatives.
    return dict(case=case,rows=sequence,first=hits[0] if hits and case in POSITIVE else None)


def common(a,b):
    for i,(x,y) in enumerate(zip(a["rows"],b["rows"],strict=True)):
        if x["hashes"]!=y["hashes"] or x["frames"]!=y["frames"]:
            return i
        for key in ("blade","evidence","flags","time"):
            assert x[key]==y[key],key
    return len(a["rows"])


def run(stage,i):
    start = process_time()
    with patch.object(setup,"SEED",SEEDS[stage]):
        _,_,params,law = setup.body(i)
    p = params[2 if stage=="shift" else 0]
    trials = {key:passive(stage,i,key,p,law) for key in STAGES[stage]}
    if stage=="original":
        earlier = setup.delivery.read(old.PATH)["rows"][i]
        for case,trial in trials.items():
            saved = earlier["results"][case]
            assert saved["hashes"]==[r["hashes"] for r in trial["rows"]]
            for u,v in zip(saved["rows"],trial["rows"],strict=True):
                for k in ("strict","paired","cross"):
                    assert u[k]==v["flags"][k]
    different = common(trials["drop"],trials["line"]) if "line" in trials else None
    if different is not None:
        assert different>=4
    print(stage,i,different,round(process_time()-start,2),flush=True)
    return dict(stage=stage,i=i,trials=trials,different=different,cpu=process_time()-start)


def source_hash():
    return sha256(b"".join(p.read_bytes() for p in (Path(__file__),Path(public.__file__),
                                                     ROOT/"PROTOCOL.md"))).hexdigest()


def main():
    import cv2
    cv2.setNumThreads(1)
    for stage in sys.argv[1:]:
        if stage not in STAGES:
            raise ValueError(stage)
        if stage!="develop" and not (ROOT/"inputs.sha256").exists():
            raise ValueError("Lock readout before testing")
        for i in range(N):
            path = ROOT/f"{stage}-{i}.json.gz"
            if path.exists():
                assert archive.load(path)["source"]==source_hash()
                continue
            result = run(stage,i)
            archive.save(path,dict(result,source=source_hash()))


if __name__=="__main__":
    main()
