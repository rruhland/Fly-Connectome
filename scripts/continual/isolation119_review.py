"""Verify the optional center check against unchanged candidate decisions."""
from time import process_time
import gzip
import json

from . import isolation119_core as core, isolation119_scenes as scenes
from .isolation119_trials import ROOT, controls, source, play, wait, delivery


def review(row, h, camera, j, scene):
    p, k, cfg = row
    observer = core.Review()
    replay = wait(p[j], k, camera, cfg, scene in scenes.FREE, lambda: observer)
    return dict(scene=scene, j=j, height=h, evidence=replay["evidence"],
                accepted=bool(replay["cue"]), test=observer.result)


def run():
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    high, varied = [], []
    for i in (0, 2, 4, 6):
        p, k, _, cfg = source.source(i, 160)
        _, view, _ = play.practice.prepare("mjpg-same", i)
        for j in range(8):
            high.append(dict(review((p, k, cfg), 160, view(j), j, "open"), i=i))
        print(i, len(high), round(process_time()-start, 1), flush=True)
    rows = json.loads(gzip.decompress((ROOT/"varied.json.gz").read_bytes()))["rows"]
    for r in rows:
        h, j, scene = r["height"], r["j"], r["scene"]
        if r["evidence"] is None:
            varied.append(dict(scene=scene, j=j, height=h, evidence=None, accepted=False, test=None))
            continue
        p, k, _, cfg = source.source(0, h)
        result = review((p, k, cfg), h, scenes.Offer(j, h, scene), j, scene)
        assert list(result["evidence"]["turn"]) == r["evidence"]["turn"]
        varied.append(result)
        print(h, scene, j, result["test"], round(process_time()-start, 1), flush=True)
    delivery.store(ROOT/"core.json.gz", dict(cpu=process_time()-start, high=high, varied=varied))



def original():
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    pending = []
    def build():
        a = core.Review()
        pending.append(a)
        return a
    rows = []
    for row in controls(build):
        a = pending.pop()
        rows.append(dict(row, accepted=bool(row["cue"]), test=a.result))
    delivery.store(ROOT/"core-controls.json.gz", dict(cpu=process_time()-start, rows=rows))


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["controls"]:
        original()
    elif not sys.argv[1:]:
        run()
    else:
        raise SystemExit("Use controls or no arguments")
