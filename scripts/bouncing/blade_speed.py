"""Compare table processing on saved RGB pairs without opening a camera."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from scripts.continual.bounce_desk import blade_contour, red_face
from scripts.continual.bounce_scene import Scene
from .cameras import preview
from .ready_views import PersistentStreak


def reference_mask(image):
    b,g,r = cv2.split(image.astype(np.int16))
    return ((r>33)&(r>1.7*g+4)&(r>1.45*b+4)).astype(np.uint8)


def legacy(image):
    return blade_contour(reference_mask(cv2.GaussianBlur(image,(5,5),0)))


def compare(images,repeats):
    """Alternate order. Include reacquisition, two steady frames and preview LUT."""
    if not images or repeats<1:
        raise ValueError("Expected saved table images and a positive repeat count")
    costs = {name:[] for name in ("original","lookup")}
    for i in range(repeats+1):
        for raw in images:
            fast = raw[::12,::12].mean()<24
            seen = {}
            versions = [("original",legacy),("lookup",red_face)]
            for name,detector in versions[::1 if i%2 else -1]:
                track,scene = PersistentStreak(),Scene()
                for j in range(3):
                    stamp = 1+j/30
                    start = perf_counter()
                    frame,_ = preview(raw,fast)
                    ball = track.locate(stamp,frame)
                    split = perf_counter()
                    blade,shape = detector(frame)
                    end = perf_counter()
                    marks = scene.observe(frame,ball,blade,shape)
                    elapsed = perf_counter()-start
                    if i:
                        costs[name].append([1000*(end-split),1000*elapsed])
                    values = [blade,shape,marks["ball"],marks["blade"],marks["shape"],marks["transform"]]
                    if j in seen:
                        for a,b in zip(values,seen[j],strict=True):
                            np.testing.assert_array_equal(a,b)
                    seen[j] = values
    return dict(images=len(images),frames_per_method=len(costs["lookup"]),
                ms={k:dict(blade=q[:,0].tolist(),total=q[:,1].tolist())
                    for k,v in costs.items() for q in [np.percentile(v,[50,95],axis=0).round(3)]})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path,nargs="?",default=Path("runs/visibility/held"))
    cli.add_argument("--repeats",type=int,default=10)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    images = [np.ascontiguousarray(np.load(path,allow_pickle=False)[0,:,:,::-1])
              for path in sorted(args.folder.glob("*.npy"))]
    print(json.dumps(compare(images,args.repeats)))


if __name__=="__main__":
    main()
