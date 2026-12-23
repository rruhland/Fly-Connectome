"""Offline camera/encoder alignment on a shared host clock. No camera or bus imports."""
from base64 import b64encode
from math import degrees
import json
from zipfile import ZipFile

import numpy as np


def review_clip(path,record,arm):
    """Keep actual frames and terminal feedback, including missing marks after release."""
    active = record["active"]
    def ms(stamp):
        return round(1000*(stamp-active),3)

    with ZipFile(path) as archive:
        meta = json.loads(archive.read("frames.json"))
        if meta["active"] != active:
            raise ValueError("Clip and log have different trigger times")
        def frames(name):
            return [[ms(r["stamp"]),b64encode(archive.read(r["key"])).decode("ascii")]
                    for r in meta[name]]
        table,wrist = frames("table"),frames("wrist")
    if not table and not wrist:
        raise ValueError("No camera frames in clip")
    rows = [r for r in record["exchanges"] if r["sampled"]>=active]
    if not rows:
        raise ValueError("No active command exchange")
    terminal = record.get("terminal_feedback")
    measured = [(r["sampled"],r["q"][:5]) for r in rows]
    if terminal and terminal["sampled"]>measured[-1][0]:
        measured.append((terminal["sampled"],terminal["q"][:5]))
    goals = [(active,rows[0]["ref"][:5])]
    goals.extend((r["ack"],r["issued"][:5]) for r in rows if r["wrote"])

    def series(points):
        q = np.asarray([row[1] for row in points])
        z = arm.pose(q)[:,2]
        return [[ms(t),round(float(1000*(height-z[0])),2),
                 *(round(degrees(v),3) for v in delta[1:4])]
                for (t,_),height,delta in zip(points,z,q-q[0],strict=True)]

    marks = [[ms(s["sampled"]),ms(s["stamp"]),ball is not None,w is not None,face is not None]
             for s,(face,ball,w) in zip(record["samples"],record["marks"],strict=True)]
    relay = record.get("wrist_relay",{})
    events = sorted([[ms(t),label] for key,label in (("holds","Holding target"),("resumed","Tracking resumed"))
                     for t in relay.get(key,[])])
    return dict(id=path.stem,table=table,wrist=wrist,feedback=series(measured),goal=series(goals),
                marks=marks,events=events,end=record["summary"]["end"],
                stop=ms(max(measured[-1][0],rows[-1]["ack"])),speed=record["speed_deg_s"])
