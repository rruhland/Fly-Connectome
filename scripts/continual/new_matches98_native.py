"""CL2098. Fixed stationary practice probe and uncached witness, no learned policy."""
from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import new_matches98 as source

ROOT = Path("artifacts/cl2098_new_matches")
OUTPUT = ROOT/"practice.json.gz"
PLAN = ROOT/"PROTOCOL.md"
# Standard static pose published by TT301 and TT476. No game files needed.
READY = [-.018739514895045623, -1.7453292519943222, -1.6899999999973687,
         1.5873654282042282, -.7202939324473441, -.1]
PROBES = (source.Source(2098,128), source.Source(2098,128,"shell"))


def pins(files):
    paths = sorted({Path(f).resolve().relative_to(Path.cwd()) for f in files})
    return {str(f):sha256(f.read_bytes()).hexdigest() for f in paths}


def stationary(w, arena, card, shot):
    from scripts.experimental.tt462_streak_match import PointCounter
    arena.launch(shot, card=card)
    arena.partner.reset(seed=card["seed"])
    u = np.zeros(len(arena.joints))
    counter = PointCounter(0)
    count = 0
    while True:
        _,_,done,capped,info = arena.exchange(u, w.W.motor.MP.FAR_COMMAND)
        count += 1
        counter.observe(info["events"])
        if capped:
            raise RuntimeError("Censored native practice point")
        if done:
            break
    events = list(arena.events)
    pt = dict(point_index=0, card=card, shot=shot, actions=[u.tolist()]*count,
              events=events, placements=arena.point_placements(), **counter.finish())
    w.W.validate_record(dict(stats=w.W.native_stats(events)), pt, 0)
    # Arena member lists can be reset after the next launch.
    return json.loads(json.dumps(pt, allow_nan=False))


@contextmanager
def independent(files):
    from . import rival_clearance as native
    w,far,stand,stock = native.describe(files)
    with (stand.arena_context(), w.G.S.C.speed.fast_court(), w.W.court(READY) as (a,_),
          patch.object(w.N, "S", far), w.N.course(a), w.G.S.C.NEAR.local.partner.enabled([])):
        stock.geometry(a.model, "stock")
        a.max_steps = 1000000
        yield w,a


def run():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = process_time()
    sys.setrecursionlimit(7800)
    from . import rival_clearance as native
    from scripts.experimental import tt462_streak_match as match
    files = {PLAN, Path(__file__), Path(source.__file__), Path(match.__file__), Path(native.__file__)}
    # Frozen opening order. No extra serve for a missing feed in this probe.
    fixed = [(s, i, *s.serve(i, 0)) for i in range(PROBES[0].starts) for s in PROBES]
    commitment = source.digest([(c,q) for s,i,c,q in fixed])
    print("Practice draw commitment", commitment, flush=True)
    rows = []
    with native.court(READY, files) as (w,a,_,_):
        for s,i,c,q in fixed:
            if process_time()-started >= 380:
                break
            pt = stationary(w, a, c, q)
            rows.append(dict(window=s.window, i=i, point=pt))
            if len(rows)%32 == 0:
                print(len(rows), round(process_time()-started, 2), flush=True)
    native_cpu = process_time()-started
    with independent(files) as (w,a):
        for row in rows[:16]:
            s = source.Source(2098,128,row["window"])
            c,q = s.serve(row["i"],0)
            pt = row["point"]
            if pt["card"] != c or pt["shot"] != q:
                raise ValueError("Unexpected opening")
            row["proof"] = w.replay(a, pt, 0)
    data = dict(pins=pins(files), commitment=commitment, cpu_native=native_cpu,
                cpu=process_time()-started, rows=rows)
    with OUTPUT.open("xb") as f:
        f.write(gzip.compress(json.dumps(data, allow_nan=False, separators=(",",":")).encode(),
                              compresslevel=4, mtime=0))
    print(data["cpu"], len(rows), flush=True)


if __name__ == "__main__":
    run()
