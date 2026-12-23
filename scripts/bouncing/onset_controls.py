"""Paired table and wrist controls. Only the evaluator knows the release time."""
import json

import cv2
import numpy as np

from scripts.continual.bounce_onset import Pause
from scripts.continual.bounce_desk import red_face, blade_reference
from .desk import DeskFrames

CASES = ("empty","hold","tremor","shake","outlier","move","arc","fall")


def motion(t,scenario):
    if scenario=="move":
        return np.clip(t-1.,0.,.6)*.09
    if scenario=="arc":
        return .05*np.sin(2*np.pi*t*1.12)
    if scenario=="tremor":
        return .003*np.sin(t*2*np.pi*4)
    if scenario=="fall":
        return 4.905*max(t-1.,0.)**2
    return 0.


def controls(seed,scenario):
    rng = np.random.default_rng(seed)
    fps = 30 if seed%2 else 20
    radius = rng.uniform(18,26)
    n = 2*fps
    clocks = np.arange(n)/fps+rng.uniform(0.,1/fps,(2,1))+rng.normal(0.,.0015,(2,n))
    changes = rng.normal(0.,1.5,(n,6))
    lost = rng.random((n,2))<.085
    table,arm = [],[]
    for i,(t,s) in enumerate(clocks.T):
        shift = 10.*(scenario=="shake" and 1.<=t<1.25)
        jump = 9.*(scenario=="outlier" and i==fps)
        u,v,p,q,a,b = changes[i]
        mark = [405+u,375-10.8*radius+v+shift+jump+motion(t,scenario)*radius/.020,radius]
        other = [330+p,105+q+motion(s,scenario)*1000.,26.]
        table.append(dict(stamp=t+.028,mode="auto",fast=fps==30,blade=[405+a,375+b+shift],
                          ball=None if lost[i,0] or scenario=="empty" else mark))
        arm.append(dict(stamp=s+.028,mode="auto",fast=fps==30,
                        ball=None if lost[i,1] or scenario=="empty" else other))
    return dict(table=table,arm=arm)


def onset(data,reference,*,until=2.04,extra=None):
    views = {k:DeskFrames(reference,-1.) for k in ("prior","paired","aligned","firm","bridge")}
    for k,v in views.items():
        if k!="prior":
            v.track = Pause(reference,firm=k in ("firm","bridge"),bridge=k=="bridge")
            v.latest_wrist = k!="aligned"
    if extra is not None:
        views["extra"] = v = DeskFrames(reference,-1.)
        v.track = extra(reference)
        v.latest_wrist = True
    result = dict.fromkeys(views)
    for time in np.arange(0,until,1/30):
        if all(x is not None for x in result.values()):
            break
        # Independent table and wrist processing availability.
        rows = {k:[r for r in data[k] if r["stamp"]+cost<=time]
                for k,cost in (("table",.009),("arm",.001))}
        for k,v in views.items():
            if result[k] is not None:
                continue
            for t,_,blade,_,pair in v.take(rows,time):
                v.track.observe(t,*pair,blade)
                if v.track.released:
                    result[k] = round(1000*(time-1.))
                    break
    return result


def stress(first,count,case):
    rows = [onset(controls(seed,case),[405,375,82]) for seed in range(first,first+count)]
    report = {}
    for k in rows[0]:
        values = [r[k] for r in rows if r[k] is not None]
        report[k] = dict(triggers=len(values),early=sum(t<0 for t in values),
                         median_ms=float(np.median(values)) if values else None,
                         extra=sum(r[k] is not None and r["prior"] is None for r in rows))
    return report


def pixels(seed,case,negative,background=None):
    """Two independent appearances and phases with one release clock."""
    from .desk_pixels import sequence
    from .ready_views import LightTrack
    data = dict(table=[],arm=[])
    refs = []
    stop = 2.
    for i,key in enumerate(data):
        tracker = LightTrack()
        for index,(t,frame,_,impact) in enumerate(sequence(seed+i*200000,case,
                background if not i else None,negative=negative,pause_frames=10,compress=False)):
            # The evaluator cuts the record at first impact, irrespective
            # of processing latency. Only the images enter the detector.
            stop = min(stop,1.+impact)
            blade,shape = (None,None) if i else red_face(frame)
            if index<3:
                if not i:
                    refs.append(dict(blade=blade,shape=shape))
                continue
            stamp = t+1.+.018
            data[key].append(dict(stamp=stamp,mode="auto",fast=case in ("fast","dim"),
                                  ball=tracker.locate(stamp,frame),blade=blade))
    try:
        ref = blade_reference(refs)
    except ValueError:
        return None
    return onset(data,ref,until=stop)


def appearance(first,count,case,background=None):
    cv2.setNumThreads(1)
    positive,held = [[pixels(seed,case,negative,background) for seed in range(first,first+count)]
                     for negative in (False,True)]
    acquired = [p for p in positive if p is not None]
    out = dict(blade=len(acquired),attempts=count)
    for k in acquired[0] if acquired else []:
        times = [p[k] for p in acquired if p[k] is not None]
        out[k] = dict(detected=len(times),early=sum(t<0 for t in times),
                      false=sum(p is not None and p[k] is not None for p in held),
                      median_ms=float(np.median(times)) if times else None)
    return out


def archived(folder):
    """Replay selected local camera marks in table order without exposing images.

    There are no logged callback availability times. Never take a wrist
    sighting newer than the table frame. These short segments were selected
    from the recorded trajectories and are not independent evaluation data.
    """
    from scripts.continual.bounce_desk import Vertical
    windows = {"observed":[737,1136],"fall":[807,868,988,1006,1067],"litmarks":[3078,3134]}
    result = []
    for name,indices in windows.items():
        lines = (folder/(name+".jsonl")).read_text().splitlines()
        rows = [json.loads(line) for line in lines]
        table,arm = [[r[1:] for r in rows if r[0]==view] for view in ("table","arm")]
        times = np.asarray([r[0] for r in arm])
        for i in indices:
            blades = [r[1] for r in table[i-5:i] if r[1] is not None]
            ref = np.r_[np.median(blades,axis=0),90.]
            states = dict(prior=Vertical(ref),firm=Pause(ref,firm=True),
                          bridge=Pause(ref,firm=True,bridge=True))
            detected = dict.fromkeys(states)
            for t,blade,ball in table[i-14:i+5]:
                j = times.searchsorted(t,"right")-1
                wrist = arm[j][2] if j>=0 and t-times[j]<.065 else None
                for key,state in states.items():
                    if state.released:
                        continue
                    state.observe(t,ball,wrist,blade)
                    if state.released:
                        detected[key] = round((t-table[i][0])*1000)
            result.append(dict(source=name,index=i,offset_ms=detected))
    return result
