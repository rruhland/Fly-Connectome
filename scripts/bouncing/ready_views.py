"""Camera input and reusable, local hand-eye fit for the attended window."""
from base64 import b64decode
from collections import deque
from dataclasses import asdict
from http.client import HTTPConnection, HTTPException
import json
import socket
from threading import Event, Thread
import time

import cv2
import numpy as np

from scripts.continual.bounce_rig import Rig
from scripts.continual.bounce_desk import red_face  # Legacy latency comparison.
from scripts.continual.bounce_contest import contest_face
from scripts.continual.bounce_edge_grip import black_face
from scripts.continual.bounce_sighting_blur import small_recovery
from scripts.continual.bounce_guide import preview_ring
from scripts.continual.bounce_mount import outline
from scripts.continual.bounce_palette import aligned,match,spots
from scripts.continual.bounce_perspective import Relight
from scripts.continual.bounce_scene import Scene  # Original latency benchmark imports this name.
from scripts.continual.bounce_survey import Lens
from .appearance import Appearance
from .checkpoint import atomic
from .feed import Frames, collect
from .live_rig import LiveRig
from .location import ADDRESS, ORIGIN
from .practice import check
from .server import configured_cameras


def save_fit(path,rig,devices,profile):
    if rig.fit is None or rig.moved or rig.key not in (("auto",False),("auto",True)):
        raise ValueError("Need a current two-camera survey")
    lenses = [{k:np.asarray(v).tolist() for k,v in asdict(lens).items()}
              for lens in (rig.fit.fixed,rig.fit.wrist)]
    data = dict(version=1,devices=devices,profile=profile,roll=rig.roll,
                quality=rig.quality,lenses=lenses,fast=rig.key[1])
    with atomic(path) as file:
        file.write(json.dumps(data,allow_nan=False).encode())


def load_fit(path,arm,devices,profile):
    data = json.loads(path.read_bytes())
    if data["version"]!=1 or data["devices"]!=devices or data["profile"]!=profile:
        raise ValueError("Camera or alignment changed. Run Setup again.")
    rig = LiveRig(arm,time.perf_counter())
    rig.key = ("auto",data.get("fast",False))
    rig.roll = float(data["roll"])
    rig.quality = data["quality"]
    rig.fit = Rig(*(Lens(np.array(d["center"]),np.array(d["rotation"]),
                         np.array(d["origin"]),float(d["focal"])) for d in data["lenses"]))
    for lens in (rig.fit.fixed,rig.fit.wrist):
        if (lens.center.shape!=(2,) or lens.origin.shape!=(3,) or lens.rotation.shape!=(3,3)
                or not all(np.isfinite(x).all() for x in (*vars(lens).values(),rig.roll))
                or lens.focal<=0 or not np.allclose(lens.rotation@lens.rotation.T,np.eye(3))):
            raise ValueError("Invalid camera fit. Run Setup again.")
    return rig


def survey(arm,follower,cart,feed,stop,notify):
    start = time.perf_counter()
    frames,rig = Frames(start),LiveRig(arm,start)
    for i in range(600):
        if stop.wait(max(0.,start+i/30-time.perf_counter())):
            return None
        q = np.array(cart.q_from_raw(follower.holding_status())[:5])
        now = time.perf_counter()
        data = feed.read()
        check(data,time.perf_counter(),fast=feed.fast)
        status = collect(rig,frames,data,now,q)
        if i%6==0:
            hint = ("Move the supported paddle sideways, up and in depth" if i<300 else
                    "Show the ball in both views at varied distances")
            notify(f"Setup   {20-i//30} s",f"{hint}\nBlade poses  {status['blades']}     Ball pairs  {status['pairs']}")
    notify("Fitting cameras","Keep the arm supported")
    rig.solve()
    return rig


def remote(conn,index,stamp,fast=False):
    conn.request("POST",f"/frame/{index}",
                 body=json.dumps(dict(mode="auto",fast=fast,after=stamp)),
                 headers={"Content-Type":"application/json","Origin":ORIGIN})
    response = conn.getresponse()
    data = json.loads(response.read())
    if response.status!=200:
        raise RuntimeError(data.get("error","Monitor unavailable"))
    return data


def orange_ball(image,*,floor=136):
    """Local 40 mm orange ball profile for a bright monitor behind a red blade."""
    mask = cv2.inRange(cv2.cvtColor(image,cv2.COLOR_BGR2HSV),(8,158,floor),(32,255,255))
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    for contour in sorted(cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],
                          key=cv2.contourArea,reverse=True):
        area = cv2.contourArea(contour)
        if area < 300:
            break
        if len(contour)<10:
            continue
        x,y,w,h = cv2.boundingRect(contour)
        if min(x,y,image.shape[1]-x-w,image.shape[0]-y-h)<=1:
            continue
        (u,v),(a,b),_ = cv2.fitEllipse(contour)
        if 19<a<=b<105 and a>.57*b and .77<4*area/(np.pi*a*b)<1.09:
            return (u,v,float(np.sqrt(a*b)/2))
    return None


class OrangeTrack:
    """Extend an acquired circle through a short vertical exposure streak."""
    def __init__(self):
        self.last = None

    def locate(self,stamp,image):
        ball = orange_ball(image)
        if ball is not None:
            self.last = stamp,ball
            return ball
        if self.last is None or not 0 < stamp-self.last[0] <= .16:
            return None
        x,y,r = self.last[1]
        # The screen mixes blue into the moving orange ball. Only relax
        # saturation near a recent circle, never to acquire a new object.
        hsv = cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv,(6,85,85),(32,255,255))
        mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        options = []
        for contour in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            u,v,w,h = cv2.boundingRect(contour)
            if not (1.1*r<w<2.7*r and 2.4*r<h<6.5*r and h>1.35*w):
                continue
            if min(u,v,image.shape[1]-u-w,image.shape[0]-v-h)<=1:
                continue
            dx,dy = u+w/2-x,v+h/2-y
            area = cv2.contourArea(contour)
            if (abs(dx)<1.4*r and .35*r<abs(dy)<8*r and
                    area>max(1.8*r*r,.28*w*h)):
                options.append((abs(dx)+.18*abs(dy),u+w/2,v+h/2))
        if options:
            _,u,v = min(options)
            # Blur changes the long axis, not the sphere's apparent size.
            return u,v,r
        return None


def partial_orange(image,*,dark=False):
    """Look for a surviving circular rim when the blade or fingers touch it."""
    low = (6,148,72) if dark else (7,148,150)
    mask = cv2.inRange(cv2.cvtColor(image,cv2.COLOR_BGR2HSV),low,(31,255,255))
    mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    options = []
    for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]:
        x,y,w,h = cv2.boundingRect(c)
        if not (19<=min(w,h) and max(w,h)<95 and min(w,h)>.69*max(w,h)):
            continue
        if min(x,y,image.shape[1]-x-w,image.shape[0]-y-h)<=1:
            continue
        (u,v),r = cv2.minEnclosingCircle(c)
        fill = cv2.contourArea(c)/(np.pi*r*r)
        if fill<.44:
            continue
        rim = np.linalg.norm(c[:,0]-[u,v],axis=1)
        support = np.mean(rim>.85*r)
        if support>.41:
            options.append((fill+support,u,v,r))
    if options:
        _,u,v,r = max(options)
        return u,v,r
    return None


class LightTrack(OrangeTrack):
    """Recover dark spheres from chroma when the bright profile fails."""
    def locate(self,stamp,image):
        bright = super().locate(stamp,image)
        if bright is not None:
            return bright
        # Use the high end of the local luminance distribution to exclude
        # sensor noise. Keep a separate ceiling for a bright monitor.
        peak = np.percentile(image[::12,::12].max(axis=2),85)
        floor = round(float(np.clip(.58*peak,43,82)))
        smooth = cv2.GaussianBlur(image,(5,5),1.)
        dim = orange_ball(smooth,floor=floor)
        if dim is None:
            dim = partial_orange(smooth,dark=peak<115)
        if dim is not None and self.last is not None and 0<stamp-self.last[0]<.12:
            # A remote orange patch should not steal the dim track on a
            # single noisy frame. Do allow a large vertical fall.
            x,y,r = self.last[1]
            if abs(dim[0]-x)>3*r or abs(dim[1]-y)>10*r:
                return None
        if dim is not None:
            self.last = stamp,dim
            return dim
        return None


class Streak(LightTrack):
    """Short fallback seeded by a regular detection, never by its own output."""
    def __init__(self):
        super().__init__()
        self.seed = None

    @staticmethod
    def recover(image,prior):
        """Relax saturation locally where a moving ball mixes with the background."""
        x,y,r = prior
        rows,cols = image.shape[:2]
        x0,x1 = max(0,int(x-3.2*r)),min(cols,int(x+3.2*r))
        y0,y1 = max(0,int(y-8*r)),min(rows,int(y+10*r))
        if x0>=x1 or y0>=y1:
            return None
        hsv = cv2.cvtColor(image[y0:y1,x0:x1],cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv,(7,80,48),(31,255,255))
        mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        choices = []
        for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            a,b,w,h = cv2.boundingRect(c)
            if (not 1.2*r<w<2.6*r or not 1.45*r<h<5.8*r
                    or min(a,b,x1-x0-a-w,y1-y0-b-h)<2):
                continue
            area = cv2.contourArea(c)
            if area<max(1.65*r*r,.53*w*h):
                continue
            m = cv2.moments(c)
            u,v = x0+m["m10"]/area,y0+m["m01"]/area
            if abs(u-x)<1.55*r and abs(v-y)<8*r:
                choices.append((abs(u-x)+.25*abs(v-y),u,v))
        if choices:
            _,u,v = min(choices)
            return u,v,r
        return None

    def locate(self,stamp,image):
        mark = super().locate(stamp,image)
        if self.seed is not None:
            t,prior = self.seed
            x,y,r = prior
            dt = stamp-t
            if r>=15 and 0<dt<.115:
                if (mark is None or not .69*r<mark[2]<1.52*r
                        or abs(mark[0]-x)>2*r or abs(mark[1]-y)>9*r):
                    found = self.recover(image,prior)
                    if found is not None:
                        self.last = stamp,found
                        return found
        if mark is not None:
            self.seed = stamp,mark
        return mark


class PersistentStreak(Streak):
    """Keep the last local search through a brief jump to distant clutter."""
    def locate(self,stamp,image):
        seed = self.seed
        mark = super().locate(stamp,image)
        if seed is not None and mark is not None:
            when,(x,y,r) = seed
            if (r>=15 and 0<stamp-when<.115 and mark[2]<.74*r
                    and (abs(mark[0]-x)>2*r or abs(mark[1]-y)>9*r)):
                self.last = self.seed = seed
                return None
        return mark


def draw_ring(image,ring,marks):
    """Paint only on the post-detection preview copy."""
    projected = preview_ring(ring,marks,image.shape)
    if projected is None:
        return
    u,v,radius = projected
    foreground = (182,245,90) if ring[2] else (255,224,95)
    for angle in range(0,360,60):
        for color,width in (((35,30,18),6),(foreground,3)):
            cv2.ellipse(image,(u,v),(radius,radius),0,angle,angle+39,color,width,cv2.LINE_AA)


class Views:
    """Use the monitor if present. Otherwise open the LeLab cameras locally."""
    # The owner publishes one immutable snapshot to both workers.
    # None skips extra masks, () searches, a pair selects the overlay.
    colors = None
    edge_grip = False
    clips = None

    def __init__(self,*,orange=False,fast=False,desk=False,edge_grip=False,direct=False):
        self.edge_grip = edge_grip
        self.orange = orange
        self.fast = fast
        self.desk = desk
        self.cameras = configured_cameras(native=desk and orange)
        self.devices = [[c.index,c.rotation] for c in self.cameras]
        if edge_grip:
            self.devices[1][1] = (self.devices[1][1]-90)%360
        self.rows = [deque(maxlen=12),deque(maxlen=12)]
        self.previews = [None,None]
        self.drop_ring = None
        self.closed = Event()
        self.workers = []
        if direct:
            self.remote = False
            return
        try:
            with socket.create_connection(ADDRESS,timeout=.5):
                self.remote = True
        except OSError:
            self.remote = False

    def __enter__(self):
        for index in range(2):
            worker = Thread(target=self.poll,args=(index,),daemon=True)
            self.workers.append(worker)
            worker.start()
        return self

    def __exit__(self,*args):
        self.closed.set()
        for worker in self.workers:
            worker.join(timeout=2.5)
        if not self.remote:
            for camera in self.cameras:
                camera.stop()

    def read(self):
        return dict(table=list(self.rows[0]),arm=list(self.rows[1]))

    def settle(self):
        """Try short exposure first. Settle on auto in a dim room or at low FPS."""
        until = time.perf_counter()+4.
        while time.perf_counter()<until and not self.closed.is_set():
            if all(len(r)>=10 for r in self.rows):
                break
            self.closed.wait(.05)
        if not fast_usable(self.read()):
            self.fast = False
            self.closed.wait(.5)

    def poll(self,index):
        camera = self.cameras[index]
        stamp = 0.
        detector = Appearance(ellipses=True,rescue=True,dim=True)
        orange = (PersistentStreak() if index==0 else LightTrack()) if self.desk else OrangeTrack()
        scene = Relight() if self.desk and index==0 else None
        conn = HTTPConnection(*ADDRESS,timeout=2)
        try:
            while not self.closed.is_set():
                try:
                    frame = (remote(conn,index,stamp,self.fast) if self.remote else
                             camera.frame("auto",stamp,self.fast))
                    if not frame or frame["stamp"]<=stamp:
                        self.closed.wait(.003)
                        continue
                    stamp = frame["stamp"]
                    native = self.desk and self.orange and not self.remote
                    image = (frame["image"] if native else
                             cv2.imdecode(np.frombuffer(b64decode(frame["jpeg"]),np.uint8),1))
                    vision = {} if native else frame["vision"]
                    if index==1 and self.edge_grip:
                        image = cv2.rotate(image,cv2.ROTATE_90_COUNTERCLOCKWISE)
                    ball = None if native else frame["ball"]
                    if self.orange:
                        ball = orange.locate(stamp,image)
                        if self.edge_grip and self.desk and index==0 and ball is None:
                            ball = small_recovery(orange,stamp,image)
                    elif vision.get("detector")!="vision11":
                        # Older monitor. Apply the current detector to its preview.
                        ball = detector.locate(image)
                    face = vision.get("blade")
                    shape = vision.get("shape")
                    if self.desk and index==0:
                        face,shape = black_face(image) if self.edge_grip else contest_face(image)
                    elif self.orange and index==0:
                        # With the paddle clipped, small red objects on the desk
                        # can otherwise drive a spurious camera rotation.
                        if self.fast:
                            # Use the shadow-lifted image for the red blade too.
                            face,shape = outline(image[:,:,::-1]) or (None,None)
                        if shape is None or np.linalg.eigvalsh(shape)[-1]<45**2:
                            face = None
                    row = dict(stamp=stamp,mode=frame["mode"],fast=frame["fast"],
                               light=float(image[::8,::8].mean()),ball=ball,blade=face,shape=shape)
                    if scene is not None:
                        # Retain raw measurements for survey, lift and stereo.
                        row["registered"] = scene.observe(image,ball,face,shape)
                        # A bounded table buffer for the release comparison.
                        # Never retain an annotated preview or log these pixels.
                        row["gray"] = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
                        # Native preview drawing uses a separate copy below.
                        # The color strip shares the same 12-frame buffer.
                        if native:
                            row["edge_color"] = image
                    elif native and index==1:
                        # Only the post-hold comparison reads this unannotated view.
                        row["wrist_color"] = image
                    colors = self.colors
                    if colors is not None:
                        row["spots"] = spots(image)
                    if self.desk:
                        row["processed"] = time.perf_counter()
                        row["native"] = native
                    self.rows[index].append(row)
                    if native:
                        clips = self.clips
                        if clips is not None:
                            clips.frame(index,stamp,image)
                        image = image.copy()  # Preview marks never enter a shared frame.
                    if colors:
                        if scene is None:
                            ball = match(row["spots"],colors[1])
                        else:
                            marks = row["registered"]
                            spot = match(aligned(row["spots"],marks["transform"]),colors[0])
                            ball = None if spot is None else preview_ring(
                                (marks["scene"],spot,False),marks,image.shape)
                    if ball is not None:
                        x,y,r = np.rint(ball).astype(int)
                        cv2.circle(image,(x,y),r,(92,255,142),3)
                    if face is not None and index==0:
                        cv2.drawMarker(image,tuple(np.rint(face).astype(int)),(255,217,59),0,24,3)
                    if scene is not None:
                        draw_ring(image,self.drop_ring,row["registered"])
                    if index==1 and self.edge_grip:
                        portrait = cv2.resize(image,(180,240),interpolation=cv2.INTER_AREA)
                        small = cv2.copyMakeBorder(portrait,0,0,70,70,cv2.BORDER_CONSTANT)
                    else:
                        small = cv2.resize(image,(320,240),interpolation=cv2.INTER_AREA)
                    label = f"{frame['fps']:.0f} fps"
                    if scene is not None:
                        label += f" {(row['processed']-stamp)*1000:.0f} ms"
                    if ball is not None:
                        label += " Ball"
                    if face is not None and index==0:
                        label += " Blade"
                    if scene is not None:
                        matrix = row["registered"]["transform"]
                        if matrix is None:
                            label += " • Finding"
                        elif abs(matrix[0,2])+abs(matrix[1,2])>3:
                            label += " • Aligned"
                    self.previews[index] = stamp,cv2.imencode(".ppm",small)[1].tobytes(),label
                except (OSError,HTTPException,RuntimeError,ValueError,cv2.error) as exc:
                    conn.close()
                    self.previews[index] = 0,None,str(exc)
                    self.closed.wait(.5)
        finally:
            conn.close()


def fast_usable(data):
    for rows in data.values():
        rows = rows[-10:]
        if (len(rows)<10 or not all(r["fast"] for r in rows)
                or rows[-1]["stamp"]-rows[0]["stamp"]>9/24
                or np.median([r["light"] for r in rows])<42):
            return False
    return True
