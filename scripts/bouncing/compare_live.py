"""Short comparison on an already-running Auto monitor. No images saved."""
import argparse
from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from http.client import HTTPConnection
import json
import time

import cv2
import numpy as np

from .appearance import Appearance
from .location import ADDRESS, ORIGIN
from .identify import tracks


def summarize(rows):
    if len(rows) < 2:
        raise ValueError("Insufficient frames")
    pairs = [(a, b) for _, a, b, *_ in rows if a is not None and b is not None]
    errors = [np.linalg.norm(np.subtract(a[:2], b[:2])) for a, b in pairs]
    return dict(n=len(rows), delivered_fps=round((len(rows)-1)/(rows[-1][0]-rows[0][0]), 2),
                baseline=sum(a is not None for _, a, *_ in rows),
                revised=sum(b is not None for _, _, b, *_ in rows),
                within_three=sum(float(e) <= 3 for e in errors), both=len(pairs),
                added=sum(a is None and b is not None for _,a,b,*_ in rows),
                lost=sum(b is None and a is not None for _,a,b,*_ in rows),
                timing_ms_p50_p95=np.percentile([row[3:] for row in rows], [50,95], axis=0)
                .round(2).tolist())


def compare(index, stamp, count=120, *, rescue=False, dim=False):
    connection = HTTPConnection(*ADDRESS, timeout=2)
    models = (Appearance(ellipses=rescue or dim,rescue=dim),
              Appearance(ellipses=True,rescue=rescue or dim,dim=dim))
    rows = []
    try:
        for _ in range(count):
            connection.request("POST", f"/frame/{index}",
                               body=json.dumps(dict(mode="auto", fast=False, after=stamp)),
                               headers={"Content-Type": "application/json",
                                        "Origin": ORIGIN})
            response = connection.getresponse()
            frame = json.loads(response.read())
            if response.status != 200 or not frame or frame["stamp"] <= stamp:
                raise RuntimeError("Monitor feed interrupted")
            stamp = frame["stamp"]
            image = cv2.imdecode(np.frombuffer(b64decode(frame["jpeg"]), np.uint8), 1)
            t = time.perf_counter()
            a = models[0].locate(image)
            mid = time.perf_counter()
            b = models[1].locate(image)
            end = time.perf_counter()
            rows.append((stamp, a, b, (mid-t)*1000, (end-mid)*1000, (end-stamp)*1000))
    finally:
        connection.close()
    return rows if dim else summarize(rows)


def run(*, rescue=False, dim=False):
    cv2.setNumThreads(1)
    recent = tracks()
    starts = []
    for name in ("table","arm"):
        if not recent.get(name):
            raise ValueError("Both cameras must be active")
        r = recent[name][-1]
        if r["mode"] != "auto" or r["fast"] or time.perf_counter()-r["stamp"] > .2:
            raise ValueError("Use Auto with normal exposure on the running monitor")
        starts.append(r["stamp"])
    with ThreadPoolExecutor(max_workers=2) as workers:
        data = dict(zip(("table","arm"), workers.map(partial(compare, rescue=rescue,dim=dim), (0,1), starts)))
    if not dim:
        return data
    return paired(data)


def paired(data):
    """Compare both detectors on identical decoded images and exposure times."""
    from .feed import Frames
    report = {k:summarize(v) for k,v in data.items()}
    for i,name in enumerate(("baseline","revised"),1):
        frames = {k:[dict(stamp=r[0],mode="auto",fast=False,ball=r[i],blade=None)
                     for r in rows] for k,rows in data.items()}
        ok = [all(p is not None for p in pair)
              for *_,pair in Frames(0.).take(frames,np.inf)]
        report[name] = dict(pairs=sum(ok),consecutive=sum(a and b for a,b in zip(ok,ok[1:])))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rescue", action="store_true")
    mode.add_argument("--dim", action="store_true")
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
