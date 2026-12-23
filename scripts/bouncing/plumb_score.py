"""Closed-loop camera-local leveling between simulated SO-101 drops only."""
from collections import deque

import cv2
import numpy as np

from scripts.continual.bounce_desk import blade_reference
from scripts.continual.bounce_plumb import Plumb, observe
from scripts.continual.bounce_rim import rim_face
from .energy_score import Comparison as Ready
from .exposure_score import expose
from .label_score import run_cli
from .outline_audit import project
from .plate_score import Drive, HOME, DT
from .load_score import Loaded, LoadDrive


def joints(pair):
    return np.array([0.,0.,0.,*pair])


def settle(body,request):
    """Simulate changing the starting wrist and roll reference from rest."""
    drive = (LoadDrive if isinstance(body,Loaded) else Drive)(np.zeros(5),body)
    drive.issue(0.,joints(request))
    for i in range(150):
        drive.advance(i*DT)
    return drive.q[3:].copy()


def camera_axes(yaw,down,roll):
    side = np.array([np.cos(yaw),np.sin(yaw),0.])
    forward = np.array([-np.sin(yaw),np.cos(yaw),0.])
    look = np.cos(down)*forward+[0.,0.,-np.sin(down)]
    vertical = np.cross(look,side)
    c,s = np.cos(roll),np.sin(roll)
    return np.stack((c*side+s*vertical,c*vertical-s*side,look))


class Setup:
    """One repeatable grip and camera per drive. All hidden state stays here."""
    def __init__(self,begin,index,body,transfer,request,change=False):
        self.request = request
        self.offset = settle(body,request)
        rng = np.random.default_rng(110000+begin)
        self.rest = HOME+np.deg2rad(rng.uniform(-3,3,5))
        self.mount = np.deg2rad(rng.normal(0.,1.9 if transfer else 1.1,2))
        self.flex = rng.uniform(.86,1.12)
        self.ratios = rng.uniform(.78,1.22,3) if transfer else np.ones(3)
        if change:
            rng = np.random.default_rng(130000+begin)
        self.focal = rng.uniform(480.,780.)
        self.rotation = camera_axes(*np.deg2rad(rng.uniform([0.,3.,-9.],[360.,16.,9.])))
        self.center = self.focal/rng.uniform(850.,1110.)*np.r_[
            rng.uniform([0.,96.],[100.,129.])/self.focal,1.]
        self.variation = np.deg2rad(np.random.default_rng(120000+begin+index).normal(0.,.18,2))

    def pose(self,home):
        return self.rest+joints(self.offset)

    def initialize(self,world):
        if hasattr(world,"ratios"):
            world.ratios = self.ratios.copy()
        world.flex = self.flex
        world.mount = self.mount+self.variation+self.flex*self.offset*[self.ratios[2],1.]
        world.blade,world.normal = world.pose(world.home)
        self.world = world
        self.origin = self.center+self.rotation@(world.jac@joints(self.offset))
        self.initial = world.normal.copy()
        self.tilt = float(np.rad2deg(np.arccos(self.initial[2])))

    def image(self,p):
        q = self.origin+self.rotation@p
        return [320.,240.]+self.focal*q[:2]/q[2]

    def rim(self):
        w = self.world
        return project(self.origin+self.rotation@w.blade,self.rotation@w.normal,self.focal)

    def attach(self,cam):
        rng = np.random.default_rng(int(cam.times[1]*1.e9)+765)
        cam.origin = self.image(np.zeros(3))
        cam.scale = self.focal/self.origin[2]
        cam.r = .076*cam.scale
        capture = cam.capture
        pixels = hasattr(cam,"render")
        if pixels:
            cam.ball_r = round(.020*cam.scale)
            recent = deque(maxlen=cam.history.maxlen)
            def render(blade,centers,light,i):
                image = cam.background.copy()
                pts = np.rint(self.rim()*16).astype(np.int32)
                cv2.fillConvexPoly(image,pts,(24,28,173),cv2.LINE_AA,shift=4)
                if len(centers) and recent:
                    expose(image,np.asarray(recent),cam.ball_r,cam.color)
                lut = np.clip(np.arange(256)[:,None]*cam.tint*light,0,255).astype(np.uint8)
                image = cv2.LUT(image,lut.reshape(256,1,3))
                grain = np.roll(cam.noise,i*23,axis=0)
                image = cv2.add(image,cv2.merge([grain]*3),dtype=cv2.CV_8U)
                return cv2.GaussianBlur(image,(5,5),1.15)
            cam.render = render
            refs = []
            for i in range(3):
                c,m = cam.face(render(None,[],cam.light,i))
                refs.append(dict(blade=c,shape=m))
            try:
                cam.reference = blade_reference(refs)
            except ValueError:
                cam.reference = None

        def step(t,w):
            due = t>=cam.times[0] and w.ball[2]<1.
            if pixels and w.ball[2]<1.:
                recent.append(self.image(w.ball))
            capture(t,w)
            if not due or not cam.rows["table"]:
                return
            row = cam.rows["table"][-1]
            if not pixels:
                if row["ball"] is not None:
                    row["ball"][:2] = self.image(w.ball)+rng.normal(0.,1.5,2)
                points = self.rim()+rng.normal(0.,.9,(128,2))
                c,(a,b),theta = cv2.fitEllipse(points.astype(np.float32))
                u = np.deg2rad(theta+rng.normal(0.,.35))
                basis = np.array([[np.cos(u),-np.sin(u)],[np.sin(u),np.cos(u)]])
                row["blade"] = np.array(c)+rng.normal(0.,1.,2)
                row["shape"] = (basis*np.square([a/2,b/2]))@basis.T
        cam.capture = step


PIXELS = ("view","changed","wrist_image","moved")
DRIFT = ("drift","swing","trace","shift")
TEST = ("confirm","new_grip","sluggish","camera","display","changed_view","warp","weak_warp",
        "turn_view","turn_grip")


class Comparison(Ready):
    def __init__(self,study):
        super().__init__("trail" if study in ("wrist","wrist_image","trace","sluggish","weak_warp") else "normal")
        if study in ("warp","weak_warp","turn_view","turn_grip"):
            self.study = "turn"
        self.experiment = study
        self.roles = dict(prior="pan",relative="pan",reverse_axis="pan",rotated="pan",last="pan")
        if study in PIXELS:
            self.roles = dict(prior="pan",relative="pan",reverse_axis="pan")
        if study in ("bias","remount"):
            self.roles = dict.fromkeys(("prior","relative","shrink","balance","opening","direct",
                                        "feedback"),"pan")
        if study in DRIFT:
            self.roles = dict.fromkeys(("prior","relative","drift","blend","rebound","opposite"),"pan")
        if study in ("check","grip"):
            self.roles.update(frozen="pan_frozen",cold="pan_cold",fresh="pan",broken="pan",
                              reset="reset",hold="hold")
        if study in TEST:
            self.roles = dict(prior="pan",relative="pan",rebound="pan",opposite="pan")
            if study in ("turn_view","turn_grip"):
                self.roles["weighted"] = "pan"
            if study in ("confirm","new_grip"):
                self.roles.update(frozen="pan_frozen",cold="pan_cold",fresh="pan",broken="pan",
                                  reset="reset",hold="hold")
        self.faces = dict.fromkeys(self.roles,rim_face)
        self.sensors = {}
        self.setups = {}
        self.baselines = {}

    def profiles(self,profiles):
        # The two earlier warp panels both used the fitted wrist family.
        # Vary the camera independently of the mixed drive selection here.
        if self.experiment in ("turn_view","turn_grip"):
            return profiles
        return super().profiles(profiles)

    def fixture(self,k,begin,index,body,counts):
        if index==0:
            mode = "reverse" if k=="reverse_axis" else k
            if self.experiment in TEST and k in ("frozen","fresh","broken","cold","weighted"):
                mode = "rebound"
            self.sensors[k] = Plumb(mode)
            self.baselines.pop(k,None)
        request = self.sensors[k].request() if k not in ("prior","hold","reset") else np.zeros(2)
        changed = self.experiment in ("grip","turn","wrist","transfer","wrist_image","changed",
                                      "moved","remount","swing","trace","shift",
                                      "new_grip","sluggish","camera","changed_view","warp","weak_warp",
                                      "turn_grip")
        s = Setup(begin,index,body,changed,request,
                  (self.study=="turn" or self.experiment in ("turn","moved","shift","camera"))
                  and index>=5)
        self.setups[k] = s
        return s

    def vary_world(self,camera,k):
        self.setups[k].attach(camera)

    def measurement(self,rows,active,enc,k):
        return observe(rows,active,enc,weighted=k=="weighted")

    def outcome(self,t,k,r):
        s = self.setups[k]
        bank = self.sensors[k]
        rows = [(sample["stamp"],m[1],m[0],t.frames.outlines.get(sample["stamp"]))
                for sample,m in zip(t.samples,t.marks,strict=True)]
        enc = [(x["sampled"],x["q"]) for x in t.session.log]
        measurement = self.measurement(rows,t.active,enc,k)
        offset = s.request
        if k=="feedback" and enc:
            q = np.array(enc[0][1][3:5])
            offset = q-self.baselines.setdefault(k,q)
        bank.update(measurement,offset)
        r.update(tilt=s.tilt,mount=np.rad2deg(s.mount).tolist(),requested=np.rad2deg(s.request).tolist(),
                 applied=np.rad2deg(s.offset).tolist(),reading=None,axis=None,truth=None)
        if measurement:
            r["reading"] = float(np.degrees(measurement["error"]))
            if measurement["drift"] is not None:
                r["drift"] = float(np.degrees(measurement["drift"]))
            if measurement["axis"] is not None:
                r["axis"] = measurement["axis"].tolist()
        ray = s.rotation.T@s.origin
        horizontal = np.array([-ray[1],ray[0],0.])
        horizontal /= np.linalg.norm(horizontal)
        if (s.rotation@horizontal)[0]<0:
            horizontal *= -1
        r["truth"] = float(np.degrees(np.arcsin(horizontal@s.initial)))
        c,v = np.cos(s.rest[0]),np.sin(s.rest[0])
        r["orientation"] = [float(horizontal@[v,c,0.]),float(horizontal@[-c,v,0.])]


if __name__=="__main__":
    run_cli(__doc__,("pilot","transfer","wrist","check","grip","turn","bias","remount",
                     *PIXELS,*DRIFT,*TEST),Comparison)
