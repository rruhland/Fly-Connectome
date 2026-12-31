"""CL1996. Matched overhead captures at fixed clocks on prior native game tapes."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np

from . import rival_crop as crop, rival_rgb_capture as full

ROOT = Path("artifacts/cl1996_rival_crop")
PLAN = "da6e81968c72db6e6267090e1566a278f8d9f3a79e1b6806c99662cc6524a7ae"


def cpu():
    kids = resource.getrusage(resource.RUSAGE_CHILDREN)
    return process_time()+kids.ru_utime+kids.ru_stime


def fingerprint(value):
    return sha256(json.dumps(value, allow_nan=False, sort_keys=True).encode()).hexdigest()


def active():
    """Aggregate CPU consumed by other processes with the same single-core affinity."""
    affinity = os.sched_getaffinity(0)
    rows = {}
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if int(proc.name) != os.getpid() and os.sched_getaffinity(int(proc.name)) == affinity:
                fields = (proc/"stat").read_text().rsplit(")", 1)[1].split()
                rows[proc.name] = sum(map(int, fields[11:13]))/os.sysconf("SC_CLK_TCK")
        except OSError:
            continue
    return rows


def host():
    values = dict(cpu=cpu(), wall=perf_counter(), load=list(os.getloadavg()))
    for name in ("cpu.max", "cpu.stat"):
        path = Path("/sys/fs/cgroup")/name
        if path.is_file():
            values[name] = path.read_text().strip()
    return values


def take(capture, detector):
    u, t = process_time(), perf_counter()
    img = capture()
    v, s = process_time(), perf_counter()
    obs = detector(img)
    w, r = process_time(), perf_counter()
    return img, dict(observation=obs, render_cpu=v-u, render_wall=s-t,
                     detection_cpu=w-v, detection_wall=r-s, cpu=w-u, wall=r-t)


def pair(large, small, reverse):
    if reverse:
        tile, b = take(small, crop.inclination)
        rgb, a = take(large, full.rival_rgb.inclination)
    else:
        rgb, a = take(large, full.rival_rgb.inclination)
        tile, b = take(small, crop.inclination)
    ref = rgb[:crop.SIZE, crop.LEFT:crop.LEFT+crop.SIZE]
    delta = abs(ref.astype(np.int16)-tile)
    return dict(full=a, crop=b, first="crop" if reverse else "full",
                reference_hash=sha256(ref.tobytes()).hexdigest(), crop_hash=sha256(tile.tobytes()).hexdigest(),
                pixels=int(np.count_nonzero(delta.max(axis=2))), worst=int(delta.max()), total=int(delta.sum()))


def schedule(game):
    """Use only the recovery signal that has already occurred, including missed reads."""
    cuts = [r["recovery"]+4 for r in game["requests"] if "recovery" in r]
    slots = {t: start for start in cuts for t in range(start, start+3) if t%2 == 0}
    if len(slots) != sum(2-start%2 for start in cuts):
        raise ValueError("Overlapping recovery reads")
    return slots


def replay(arena, w, sensors, game, archived, offset, panel, i):
    point, = game["points"]
    slots, exchange = schedule(game), arena.exchange
    seen, tick = [], 0

    def observe(*args, **kw):
        nonlocal tick
        if tick in slots:
            sample = pair(*sensors, bool((offset+len(seen))%2))
            seen.append(dict(tick=tick, start=slots.pop(tick), **sample))
        tick += 1
        return exchange(*args, **kw)

    with patch.object(arena, "exchange", observe):
        proof = w.replay(arena, point, point["opening_count"])
    if slots or fingerprint(proof) != fingerprint(archived["audit"]):
        raise ValueError("Incomplete observations or changed native proof")
    earlier = {r["start"]: r for r in archived["rows"]}
    for frame in seen:
        start = frame["start"]
        if start not in earlier and (panel, i, start) == (914, 7, 1562):
            continue  # No later cue in this native game, still counted above.
        old = earlier[start]["blade"][frame["tick"]-start]
        if fingerprint(frame["full"]["observation"]) != fingerprint(old):
            raise ValueError("Changed full camera observation")
    return dict(frames=seen, proof=proof)


def run(label, multisample):
    import cv2
    cv2.setNumThreads(1)
    sys.setrecursionlimit(7400)
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental.tt4_transfer_trial import _read
    from . import offer_capture as cap, stroke_states as source, stroke_phase_native as ph
    from . import rival_rgb_score as previous
    core, = os.sched_getaffinity(0)
    if not __debug__ or sha256((ROOT/"PROTOCOL.md").read_bytes()).hexdigest() != PLAN:
        raise RuntimeError("Use assertions and original protocol")
    panel = 914 if label == "transfer" else 909
    n = 4 if label == "pilot" else 24
    output = ROOT/(label+("-msaa" if multisample else "-single")+".json")
    if output.exists():
        raise FileExistsError(output)
    base = cap.game.cap.opening
    stand = base.live.base.stand
    plan = w.G.S.C.NEAR.source.PLAN
    path = source.PANELS[(909, 914).index(panel)]
    games = ph.read(path)["games"]
    archived = previous.read(panel)["games"]
    start = host()
    recorded, count = [], 0
    with (stand.arena_context(), w.G.S.C.speed.fast_court(), w.W.court(_read(plan)["ready"]) as (arena, _),
          patch.object(w.N, "S", far), w.N.course(arena), w.G.S.C.NEAR.local.partner.enabled([])):
        base.geometry(arena.model, "stock")
        arena.max_steps = 1000000
        samples = int(arena.model.vis.quality.offsamples)
        with full.lens(arena) as large, crop.lens(arena, multisample=multisample) as small:
            ready = host()
            before = active()
            for i in range(n):
                result = replay(arena, w, (large, small), games[i], archived[i], count, panel, i)
                count += len(result["frames"])
                recorded.append(result)
                print(i, count, round(cpu(), 2), flush=True)
            after = active()
            end = host()
    other = sum(max(0., t-before.get(p, 0.)) for p, t in after.items())
    record = dict(panel=panel, label=label, n=n, count=count, core=core, full_samples=samples,
                  crop_samples=small.samples, games=recorded, setup=start, ready=ready, end=end,
                  observed_cotenancy_cpu=other, plan=PLAN, total_cpu=cpu())
    with output.open("x") as f:
        json.dump(record, f, allow_nan=False, indent=2)
        f.write("\n")
    print(output, count, round(cpu(), 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", choices=("pilot", "practice", "transfer"))
    parser.add_argument("--single", action="store_true")
    args = parser.parse_args()
    run(args.label, not args.single)
