"""Evaluate following a projected release ring on a rendered desk. Fake bus only."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_aim import aim, axes, inclination, reframe
from scripts.continual.bounce_cadence import Boundary
from scripts.continual.bounce_guide import guide, suggested_height
from .cadence_score import Comparison as Current, experiment

STUDIES = ("pilot","check","controls","roll","aligned","standard","controls_roll","controls_guard")


def placement(origin,rotation,focal,ring):
    """Evaluator only. Follow the ring with no depth bias along the table."""
    # Horizontal world direction parallel to the image plane.
    side = np.cross(rotation[2],[0.,0.,1.])
    side /= np.linalg.norm(side)
    basis = np.column_stack((side,[0.,0.,1.]))
    xy = (np.asarray(ring[:2])-[320.,240.])/focal
    project = np.column_stack((np.eye(2),-xy))
    return basis@np.linalg.solve(project@rotation@basis,-project@origin)


class Comparison(Current):
    def __init__(self,clocks,transfer,mode):
        super().__init__(clocks,transfer,"timing")
        self.group = mode[:-2]
        self.roles = dict(prior="pan",relative="pan")
        if self.group=="pilot":
            self.roles.update(axis="pan",half="pan",high="pan",low="pan")
        elif self.group in ("controls","controls_roll"):
            self.roles.update(frozen="pan_frozen",broken="pan",cold="pan_cold",
                              fresh="pan",reset="reset",hold="hold")
        elif self.group=="controls_guard":
            self.roles.update(guarded="pan",straight="pan")
        elif self.group=="check":
            self.roles.update(high="pan",raised="pan")
        elif self.group in ("aligned","standard"):
            self.roles.update(hint="pan",track="pan")
        elif self.group!="roll":
            raise ValueError("Unknown projected guide study")
        hz = int(mode[-2:])
        self.regime = dict.fromkeys(self.roles,(hz,hz,0))
        self.original = {}
        self.release = {}
        self.axes = {}

    def fixture(self,k,begin,index,body,counts):
        setup = super().fixture(k,begin,index,body,counts)
        if self.group in ("roll","aligned","controls_roll","controls_guard"):
            # Turn the camera around its own optical axis, preserving
            # the same world, grip and initial paddle center in the view.
            roll = np.arctan2(setup.rotation[0,2],-setup.rotation[1,2])
            delta = np.copysign(np.deg2rad(13.),roll)-roll
            c,s = np.cos(delta),np.sin(delta)
            setup.rotation = np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])@setup.rotation
        return setup

    def history(self,memory,weights):
        if not self.group.startswith("controls"):
            super().history(memory,weights)

    def waiting(self,t,k):
        super().waiting(t,k)
        if k in ("guarded","straight"):
            f = t.frames
            f.carry = f.track = Boundary(f.track.blade,f.wrist_times,"guarded")

    def prepare(self,cam,k):
        super().prepare(cam,k)
        if self.group=="controls_guard":
            self.rigs[k].wrist_color = True
        matrix = self.axes.get(k)
        if matrix is None:
            return
        # Placement replaces the first capture callback. The registration
        # object persists and supplies one transform per table exposure.
        scene = self.rigs[k].scene
        observe = scene.observe
        self.release[k]["oriented"] = 0

        def oriented(*args):
            self.release[k]["oriented"] += 1
            return reframe(observe(*args),matrix)
        scene.observe = oriented

    def guidance(self,k):
        orient = self.group in ("aligned","standard") or self.group.startswith("controls")
        return (orient and k not in ("prior","hint","straight"),
                k not in ("prior","raised","track","straight"))

    def placement(self,cam,k):
        # Reproduce the three pre-hold images used by the setup. Use
        # recorded past cadence only, without profile labels in the hint.
        setup = self.setups[k]
        original = self.original[k] = setup.world.ball.copy()
        height = suggested_height([dict(stamp=t) for t in self.clocks[self.regime[k][0]][0][:10]])
        height += dict(high=.025,raised=.025,low=-.025).get(k,0.)
        target = original.copy()
        shift = None
        self.axes[k] = None
        blade = cam.reference
        if blade is not None:
            marks = []
            for i in range(3):
                center,shape = cam.face(cam.render(None,[],cam.light,i))
                marks.append(dict(blade=center,shape=shape))
            orient,shifted = self.guidance(k)
            if orient:
                self.axes[k] = axes(blade,inclination(blade,marks))
            ring = (aim(blade,height,marks,gain=.5 if k=="half" else 1.,parallel=k=="axis")
                    if shifted else guide(blade,height))
            if ring is not None:
                shift = float(ring[0]-blade[0])
                target = placement(setup.origin,setup.rotation,setup.focal,ring)
                # Add the same three-axis hand error to every treatment.
                target += original-[0.,0.,.2285]
        capture = cam.capture

        def follow(t,w):
            if t==0.:
                w.ball[:] = target
            capture(t,w)
        cam.capture = follow
        self.release[k] = dict(shift=shift,xyz=target.tolist(),height=height)
        super().placement(cam,k)

    def conditions(self,w,cam,k):
        # Pair the pre-intervention hand error, then verify and report
        # the actual initial ball position separately.
        state = super().conditions(w,cam,k)
        if state[:3]!=self.release[k]["xyz"]:
            raise ValueError("Incorrect release placement")
        return self.original[k].tolist()+state[3:]

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        if self.axes[k] is not None and self.release[k]["oriented"]<3:
            raise ValueError("Missing oriented table exposures")
        r.update(self.release[k])


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study",choices=[s+str(hz) for s in STUDIES for hz in (20,30)],required=True)
    cli.add_argument("--first",type=int,required=True)
    cli.add_argument("--count",type=int,default=6)
    cli.add_argument("--folder",type=Path,default=Path("runs/ready"))
    cli.add_argument("--background",type=Path,required=True)
    cli.add_argument("--transfer",action="store_true")
    cli.add_argument("--out",type=Path,required=True)
    a = cli.parse_args()
    if a.count<1:
        cli.error("Expected positive count")
    image = np.ascontiguousarray(np.load(a.background,allow_pickle=False)[0,:,:,::-1])
    result = experiment(a.first,a.count,a.folder,image,a.transfer,a.study,comparison=Comparison)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,allow_nan=False)+"\n")
