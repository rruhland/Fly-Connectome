"""Controlled change of ball color, position and visibility in synthetic frames."""
from pathlib import Path
import json

import cv2
import numpy as np

from .appearance import Appearance
from .cameras import detect

ROOT = Path("artifacts/real_bouncing/vision02")


def frames(seed):
    rng = np.random.default_rng(seed)
    for hue in (12, 44, 90, 123, 164, None):
        x,y = rng.integers([85,80],[200,170])
        r = int(rng.integers(11,24))
        color = np.uint8([[[hue or 0, 0 if hue is None else 220,230]]])
        bgr = cv2.cvtColor(color,cv2.COLOR_HSV2BGR)[0,0].tolist()
        for i in range(16):
            frame = rng.integers(26,54,(240,320,3),dtype=np.uint8)
            cv2.rectangle(frame,(8,180),(55,191),(180,55,70),-1)
            point = (int(x+3*i),int(y-1.7*i+.09*i*i))
            if i<12:
                cv2.circle(frame,point,r,bgr,-1,cv2.LINE_AA)
            frame = cv2.blur(frame,(1+2*(i%5),3))
            yield str(hue), frame, point if i<12 else None, r


def report():
    results = {}
    for seed in range(5):
        tracker = Appearance()
        for hue, frame, p, r in frames(seed):
            row = results.setdefault(hue,dict(present=0,absent=0,auto=0,orange=0,
                                               false_auto=0,false_orange=0))
            row["absent" if p is None else "present"] += 1
            for name,ball in (("auto",tracker.locate(frame)),("orange",detect(frame,"orange"))):
                if ball is not None:
                    if p is None:
                        row["false_"+name] += 1
                    elif np.linalg.norm(np.subtract(ball[:2],p)) < r*.5:
                        row[name] += 1
    return results


if __name__ == "__main__":
    result = report()
    print(result)
    (ROOT/"appearance.json").write_bytes((json.dumps(result,indent=2)+"\n").encode())
