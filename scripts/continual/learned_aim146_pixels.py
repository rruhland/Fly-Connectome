"""Responsive dual MJPG exposures at the original simulated reference envelope."""
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import learned_aim146_exposure as corrected
from .learned_aim146_exposure import bench, ROOT
from .learned_aim146_desk import desk

ROOMS = (1,5)
ROLES = ("carry","neutral")
PANELS = ("ordinary","higher")
PLAN = ROOT/"PIXELS.md"


def images(i, panel, p):
    x, camera, _ = desk.bench.play.practice.prepare("mjpg-same",i)
    np.testing.assert_array_equal(p,desk.bench.source.adjust(x,160 if panel=="higher" else 0))
    return camera


def qualified(path):
    with gzip.open(path) as f:
        data = json.load(f)["groups"]
    def scores(role):
        k = np.array([a["power"] for a in data[role]])
        return (k>=1).sum(),(k>=2).sum()+(k>=3).sum()
    a,b = scores("carry"),scores("neutral")
    return a[0]>=b[0] and a[1]>b[1]


def main():
    import cv2
    cv2.setNumThreads(1)
    locked = {corrected.source("old",panel) for panel in PANELS}
    if not all(map(qualified,locked)):
        raise ValueError("projection gate did not pass")
    files = locked|corrected.EXTRA|{PLAN,Path(__file__)}
    with patch.object(bench.rig.Control,"flow",corrected.flow):
        for panel in PANELS:
            bench.run("old",panel,ROLES,ROOMS,images,files)


if __name__ == "__main__":
    main()
