"""Replay measured desk gaps and test a later camera exposure from local ZIPs.

No motor owner or simulated continuation. The clip comparison assumes the
stationary table camera, the same detector processing lag for the next
frame, and a 30 Hz read clock after the final logged read.
"""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from scripts.continual.bounce_reacquire import Reacquire
from scripts.continual.bounce_reacquire7 import Reacquire7
from .desk import DeskFrames


def clips(path,record):
    from .ready_views import LightTrack,PersistentStreak,black_face,small_recovery
    with ZipFile(path) as z:
        info = json.loads(z.read("frames.json"))
        if info["active"]!=record["active"]:
            raise ValueError("Wrong drop log")
        data = {}
        for name,key,detector in (("table","table",PersistentStreak()),("wrist","arm",LightTrack())):
            data[key] = []
            for row in info[name]:
                t = row["stamp"]
                image = cv2.imdecode(np.frombuffer(z.read(row["key"]),np.uint8),1)
                ball = detector.locate(t,image)
                face = None
                if key=="table":
                    face = black_face(image)[0]
                    if ball is None:
                        ball = small_recovery(detector,t,image)
                data[key].append(dict(stamp=t,ball=ball,blade=face,mode="auto",fast=False))
    return data


def extension(d,data,delay):
    """Append only camera marks after the last numeric sample under a fixed delay."""
    if not all(t is not None and np.allclose(t,[[1,0,0],[0,1,0]])
               for _,t in d["table_transforms"][-3:]):
        raise ValueError("Clip comparison requires a stationary, untransformed table view")
    end = d["terminal_feedback"]["sampled"]
    camera = DeskFrames(d["survey"]["blade"],end)
    camera.latest_wrist = camera.track.released = True
    # Invert the original public height scaling at the last clear point.
    for s,(_,ball,_) in reversed(list(zip(d["samples"],d["marks"],strict=True))):
        if ball is not None and s["point"] is not None and s["point"][2]>d["center"][2]:
            camera.track.radius = .020*(camera.track.blade[1]-ball[1])/(s["point"][2]-d["center"][2]+.026)
            break
    if not camera.track.radius:
        raise ValueError("No visible initial ball scale")
    reads = []
    rows = []
    marks = []
    for i in (1,2,3):
        now = end+i/30
        available = {k:[dict(r,processed=r["stamp"]+delay,native=True)
                        for r in v if r["stamp"]+delay<=now] for k,v in data.items()}
        for t,_,face,_,pair in camera.take(available,now):
            point = camera.point(t,face,pair,np.asarray(d["center"]))
            rows.append(dict(stamp=t,sampled=now,point=point))
            marks.append([face,*pair])
        reads.append(now)
    return reads,rows,marks,camera.wrist_times


def episodes(d,tail=None):
    """Check each recorded gap up to the first decision change."""
    relay = d["wrist_relay"]
    if tail is None:
        tail = ([],[],[],[])
    times = relay["holds"]+relay["resumed"]
    if d["terminal_feedback"] and d["summary"]["end"]=="Optical stream expired":
        times = times+[d["terminal_feedback"]["sampled"]]+tail[0]
    samples = d["samples"]+tail[1]
    marks = d["marks"]+tail[2]
    timing = d["onset"]["wrist"]+tail[3]
    for start,stop in zip([None]+relay["resumed"],relay["resumed"]+[None],strict=True):
        reads = sorted(t for t in times if (start is None or t>start) and (stop is None or t<=stop))
        if not reads or reads[0] not in relay["holds"]:
            continue
        def replay(method):
            gap = method(wrist_times=[])
            for t in reads:
                n = sum(s["sampled"]<=t for s in samples)
                gap.wrist_times = timing[:n]
                result = gap.regain(t,samples[:n],marks[:n],d["center"],d["survey"]["blade"])
                when = round((t-d["active"])*1000)
                if result is None:
                    return ("expired",when)
                if result is not False:
                    return ("resumed",when,round(float(result[1][2]),3))
            return ("hold",when)
        yield replay(Reacquire),replay(Reacquire7)


def audit(root):
    number = checked = displaced = 0
    for path in sorted((root/"drops").glob("*.json")):
        d = json.loads(path.read_bytes())
        if d.get("speed_deg_s")!=100 or d["summary"]["demo"]:
            continue
        number += 1
        if d.get("wrist_relay",{}).get("profile")!="react1" or "lateral7" in d:
            continue
        for old,new in episodes(d):
            checked += 1
            displaced += old[0]=="resumed" and new[0]!="resumed"
            if old!=new or new[0]=="resumed":
                print(number,"numeric",old,"->",new)
        archive = root/"clips"/(path.stem+".zip")
        if not archive.exists():
            continue
        data = clips(archive,d)
        print(number,"JPEG marks / frames",{k:(sum(r["ball"] is not None for r in v),len(v))
                                            for k,v in data.items()})
        if not d["terminal_feedback"] or not any(
                r["stamp"]>d["terminal_feedback"]["sampled"] for r in data["table"]):
            print(number,"No post-terminal table frame")
            continue
        for ms in (d["summary"]["table_processing_ms_p50_p95"][1],15,25):
            tail = extension(d,data,ms*.001)
            print(number,"with post-terminal clip at",ms,"ms processing",list(episodes(d,tail)))
    print(checked,"recorded reactive gaps,",displaced,"lost prior recoveries")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("runs/ready"))
    audit(parser.parse_args().root)
