"""CL1982. Side and wrist optical diagnostics on held and moving synthetic releases."""
from dataclasses import asdict
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import support_arc as observer
from . import release_optics_images as render, field_session_score as field

ROOT = Path("artifacts/cl1982_support_arc")


def encode_info(info):
    if info is None:
        return None
    return {k: asdict(v) if isinstance(v, observer.Arc) else v for k,v in info.items()}


def encode(base, info):
    return dict(strict=base.strict.engage, paired=base.paired, cross=base.cross,
                info=None if info is None else {k: asdict(v) if isinstance(v, observer.Arc) else v
                                                 for k, v in info.items()})


def store(name, data):
    with (ROOT/f"{name}.json.gz").open("xb") as stream:
        raw = json.dumps(data, allow_nan=False, separators=(",", ":"), default=lambda x: x.tolist())
        stream.write(gzip.compress(raw.encode(), mtime=0))


def passive(p, view, steps=13):
    world = field.c.Court(p)
    data = world.start
    watch = observer.Observer()
    rows = []
    for k in range(steps):
        frames = view.step(data)
        evidence, info = watch.read(k/30., view.blade, frames, view.images)
        rows.append(encode(evidence, info))
        data = world.step(np.zeros((1, 5)), dense=True)[0]
    return rows


def run():
    import cv2
    cv2.setNumThreads(1)
    t0 = process_time()
    seed = 198201
    params = field.d.draw(np.random.default_rng(seed), 6, 60, "desk").params
    rows = []
    for j, p in enumerate(params):
        a = seed*100+j
        for case in ("drop", "oblique", *render.NEGATIVES):
            pair = field.view(a, j%2==1, "mjpg")
            out = passive(p, render.Render(pair, a, case))
            rows.append(dict(i=j, case=case, history=out))
            print(j, case, [t for t,r in enumerate(out) if r["paired"]], [
                (t, np.round([r["info"][k]["below"] for k in ("side", "wrist")], 3).tolist())
                for t, r in enumerate(out) if r["info"]], round(process_time()-t0, 2), flush=True)
    store("pilot", dict(rows=rows, cpu=process_time()-t0))


if __name__ == "__main__":
    run()
