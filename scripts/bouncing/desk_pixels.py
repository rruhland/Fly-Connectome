"""Stress the release path on blurred, JPEG-compressed 640x480 frames.

Only numeric scores leave memory. Optional backgrounds are local private
captures. No transport or camera is opened by this benchmark.
"""
import argparse
from pathlib import Path
import json

import cv2
import numpy as np

from scripts.continual.bounce_desk import Vertical, red_face, blade_reference
from .ready_views import LightTrack, OrangeTrack


def scene(rng):
    image = np.full((480,640,3),(157,171,176),np.uint8)
    x = int(rng.uniform(320,475))
    image[:,x:] = (101,57,21)
    for y in range(35,340,17):
        cv2.line(image,(x+10,y),(int(rng.uniform(x+20,626)),y),(238,240,210),2)
    cv2.circle(image,(550,124),19,(254,255,253),-1)
    cv2.rectangle(image,(0,430),(640,480),(29,28,26),-1)
    return image


def sequence(seed,case,background=None,*,negative=False,compress=True,pause_frames=5):
    rng = np.random.default_rng(seed)
    image = scene(rng) if background is None else background.copy()
    x,y = int(rng.uniform(300,472)),int(rng.uniform(350,408))
    r = int(rng.uniform(17,25))
    cv2.ellipse(image,(x,y),(round(3.8*r),r),rng.uniform(-16,16),0,360,(26,29,181),-1)
    fps,shutter,light = dict(fast=(30,.031,.85),auto=(20,.048,1.),
        dim=(30,.031,.40),change=(20,.046,.93))[case]
    z = rng.uniform(.160,.236)
    phase = rng.uniform(0,1/fps)
    sun = rng.uniform(.86,1.14,3).astype(np.float32)
    for i in range(-pause_frames-3,int(.21*fps)+1):
        t = i/fps+phase
        # Average a moving sphere's silhouettes over the exposure. Generate
        # occlusion alpha only, no simulated center enters the tracker.
        alpha = np.zeros(image.shape[:2],np.uint8)
        held = i>=-pause_frames
        centers = []
        if held:
            for tau in np.linspace(t-shutter,t,11):
                h = z if negative else z-4.905*max(0,tau)**2
                v = y-round((h+.026)*r/.020)
                centers.append(v)
                layer = np.zeros_like(alpha)
                cv2.circle(layer,(x,v),r,1,-1)
                alpha += layer
        frame = image.astype(np.float32)
        where = alpha>0
        frame[where] += (np.float32([10,127,246])-frame[where])*(alpha[where,None]/11)
        if case=="change" and i>=0:
            light = .49
        frame *= light*sun
        frame += rng.normal(0,3,frame.shape[:2]).astype(np.float32)[:,:,None]
        pixels = np.uint8(frame.clip(0,255))
        if compress:
            _,jpg = cv2.imencode(".jpg",pixels,[cv2.IMWRITE_JPEG_QUALITY,83])
            pixels = cv2.imdecode(jpg,1)
        yield t,pixels,((x,np.mean(centers),r) if held else None),np.sqrt(z/4.905)


def evaluate(frames,trackers):
    # Isolate table appearance with a corroborating wrist assumed visible.
    refs = []
    views = {}
    rows = {k:dict(visible=0,fall=0,good=0,error=[],lead=None,false=0) for k in trackers}
    for i,(t,image,truth,impact) in enumerate(frames):
        if i<3:
            blade,shape = red_face(image)
            refs.append(dict(blade=blade,shape=shape))
            continue
        if i==3:
            try:
                reference = blade_reference(refs)
            except ValueError:
                return None
            views = {k:Vertical(reference) for k in trackers}
        if t>impact:
            break
        for k,tracker in trackers.items():
            row = rows[k]
            obs = tracker.locate(t+1,image)
            state = views[k]
            state.observe(t+1,obs,(330,110,25),None)
            if state.released and row["lead"] is None:
                row["lead"] = round(1000*(impact-t))
            if t<0:
                row["visible"] += int(obs is not None)
                row["false"] |= int(state.released)
            else:
                row["fall"] += 1
                if obs is not None:
                    error = float(np.linalg.norm(np.subtract(obs[:2],truth[:2])))
                    row["good"] += int(error<.5*truth[2])
                    row["error"].append(error)
    return rows


def panel(start,count,backgrounds=(None,),factories=None,*,compress=True):
    factories = factories or {"orange":OrangeTrack,"light":LightTrack}
    result = {}
    for case in ("fast","auto","dim","change"):
        collected = []
        for seed in range(start,start+count):
            for negative in (False,True):
                frame = backgrounds[(seed-start)%len(backgrounds)]
                data = evaluate(sequence(seed,case,frame,negative=negative,compress=compress),
                                {k:cls() for k,cls in factories.items()})
                collected.append(data)
        scores = {}
        for k in factories:
            ok = [d[k] for d in collected[::2] if d is not None]
            controls = [d[k] for d in collected[1::2] if d is not None]
            lead = [r["lead"] for r in ok if r["lead"] is not None and not r["false"]]
            scores[k] = dict(blade=len(ok),release=len(lead),
                lead_ms=round(float(np.median(lead))) if lead else None,
                false=sum(r["lead"] is not None for r in controls),
                premature=sum(r["false"] for r in ok),
                visible=sum(r["good"] for r in ok),frames=sum(r["fall"] for r in ok))
        result[case] = scores
        print(case,scores,flush=True)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start",type=int,default=92300)
    parser.add_argument("--count",type=int,default=8)
    parser.add_argument("--out",type=Path,default=Path("runs/desk/pixels.json"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    scores = panel(args.start,args.count)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(scores,indent=2)+"\n")
