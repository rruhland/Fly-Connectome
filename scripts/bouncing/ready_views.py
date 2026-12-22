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
from scripts.continual.bounce_survey import Lens
from .appearance import Appearance
from .checkpoint import atomic
from .feed import Frames, collect
from .live_rig import LiveRig
from .location import ADDRESS, ORIGIN
from .practice import check
from .server import configured_cameras


def save_fit(path,rig,devices,profile):
    if rig.fit is None or rig.moved or rig.key!=("auto",False):
        raise ValueError("Need a current two-camera survey")
    lenses = [{k:np.asarray(v).tolist() for k,v in asdict(lens).items()}
              for lens in (rig.fit.fixed,rig.fit.wrist)]
    data = dict(version=1,devices=devices,profile=profile,roll=rig.roll,
                quality=rig.quality,lenses=lenses)
    with atomic(path) as file:
        file.write(json.dumps(data,allow_nan=False).encode())


def load_fit(path,arm,devices,profile):
    data = json.loads(path.read_bytes())
    if data["version"]!=1 or data["devices"]!=devices or data["profile"]!=profile:
        raise ValueError("Camera or alignment changed. Run Setup again.")
    rig = LiveRig(arm,time.perf_counter())
    rig.key = ("auto",False)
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
        check(data,time.perf_counter())
        status = collect(rig,frames,data,now,q)
        if i%6==0:
            hint = ("Move the supported paddle sideways, up and in depth" if i<300 else
                    "Show the ball in both views at varied distances")
            notify(f"Setup   {20-i//30} s",f"{hint}\nBlade poses  {status['blades']}     Ball pairs  {status['pairs']}")
    notify("Fitting cameras","Keep the arm supported")
    rig.solve()
    return rig


def remote(conn,index,stamp):
    conn.request("POST",f"/frame/{index}",
                 body=json.dumps(dict(mode="auto",fast=False,after=stamp)),
                 headers={"Content-Type":"application/json","Origin":ORIGIN})
    response = conn.getresponse()
    data = json.loads(response.read())
    if response.status!=200:
        raise RuntimeError(data.get("error","Monitor unavailable"))
    return data


class Views:
    """Use the monitor if present. Otherwise open the LeLab cameras locally."""
    def __init__(self):
        self.cameras = configured_cameras()
        self.devices = [[c.index,c.rotation] for c in self.cameras]
        self.rows = [deque(maxlen=12),deque(maxlen=12)]
        self.previews = [None,None]
        self.closed = Event()
        self.workers = []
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

    def poll(self,index):
        camera = self.cameras[index]
        stamp = 0.
        detector = Appearance(ellipses=True,rescue=True,dim=True)
        conn = HTTPConnection(*ADDRESS,timeout=2)
        try:
            while not self.closed.is_set():
                try:
                    frame = (remote(conn,index,stamp) if self.remote else
                             camera.frame("auto",stamp,False))
                    if not frame or frame["stamp"]<=stamp:
                        self.closed.wait(.003)
                        continue
                    stamp = frame["stamp"]
                    image = cv2.imdecode(np.frombuffer(b64decode(frame["jpeg"]),np.uint8),1)
                    vision = frame["vision"]
                    ball = frame["ball"]
                    if vision.get("detector")!="vision11":
                        # Older monitor. Apply the current detector to its preview.
                        ball = detector.locate(image)
                    face = vision.get("blade")
                    self.rows[index].append(dict(stamp=stamp,mode=frame["mode"],fast=frame["fast"],
                                                 ball=ball,blade=face,shape=vision.get("shape")))
                    if ball is not None:
                        x,y,r = np.rint(ball).astype(int)
                        cv2.circle(image,(x,y),r,(92,255,142),3)
                    if face is not None and index==0:
                        cv2.drawMarker(image,tuple(np.rint(face).astype(int)),(255,217,59),0,24,3)
                    small = cv2.resize(image,(320,240),interpolation=cv2.INTER_AREA)
                    label = f"{frame['fps']:.1f} fps" + ("   •   Ball" if ball is not None else "")
                    if face is not None and index==0:
                        label += "   •   Blade"
                    self.previews[index] = stamp,cv2.imencode(".ppm",small)[1].tobytes(),label
                except (OSError,HTTPException,RuntimeError,ValueError,cv2.error) as exc:
                    conn.close()
                    self.previews[index] = 0,None,str(exc)
                    self.closed.wait(.5)
        finally:
            conn.close()
