"""CL1703. Upper bounds on repeating point velocity. No player or simulator."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import moving_patch as patch
from .moving_patch import cycle, END

ROOT = Path("artifacts/cl1703_moving_patch")
LEVER = ROOT.parent/"cl1537_arrival_skill_lever/results.json"
LOCK = "2505a5f672488175f506c8f5217755316a9356e8933f3dd888618f2d4bcbf9c8"


def summarize(speed, need):
    phase = int(np.argmax(speed))
    distances = abs(END[:, None]-END)
    window = np.minimum(distances, 1.-distances) <= .25+1.e-9
    robust = np.min(np.where(window, speed[None, :], np.inf), axis=1)
    best = int(np.argmax(robust))
    return dict(phase=END[phase], exact=speed[phase]/need, window=robust[best]/need,
                window_phase=END[best], deficit=need-speed[phase])


def assess(p, ref):
    n = ref["period"]
    need = cycle.required(n, .62)
    assert np.isclose(need, ref["demand"])
    base = patch.center(p, n)
    pitch = patch.build(p, n, base, patch.PITCH, [[1., 0.], [-1., 0.]])
    roll = patch.build(p, n, base, patch.ROLL, [[0., 1.], [0., -1.]])
    octagon = None
    results = {}
    center, rate, gap = patch.screen(p, n, base)
    for radius in (.05, .076):
        upper = center+rate*radius
        square = []
        refined = []
        gaps = [gap]
        for i in np.flatnonzero(upper >= .85*need):
            a, g1 = pitch.upper(i, radius)
            b, g2 = roll.upper(i, radius)
            gaps.extend([g1, g2])
            square.append([i, a, b])
            upper[i] = min(upper[i], a+b)
            if upper[i] >= need:
                if octagon is None:
                    octagon = patch.build(p, n, base, patch.PITCH+patch.ROLL, patch.polygon(8))
                tighter, g3 = octagon.upper(i, radius)
                assert tighter <= a+b+1.e-6
                upper[i] = min(tighter, upper[i])
                gaps.append(g3)
                refined.append([i, tighter])
        if radius == .076:
            fixed = max(ref["curves"]["settled"][k]["best"] for k in ("-0.076", "0.076"))
            assert fixed <= upper.max()+1.e-7
        results[str(radius)] = dict(center=center, angular=rate, square=square,
                                    upper=upper, refined=refined, gap=max(gaps),
                                    **summarize(upper, need))
    return dict(period=n, demand=need, radii=results)


def main():
    start = process_time()
    files = (ROOT/"PROTOCOL.md", ROOT/"SCREEN.md", LEVER, cycle.PREFIX, Path(__file__), Path(patch.__file__),
             Path(cycle.__file__), Path(__file__).with_name("fast_impact.cpp"))
    pins = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files}
    assert pins[str(ROOT/"PROTOCOL.md")] == LOCK
    leases = [r for r in json.loads(cycle.PREFIX.read_bytes())["rows"] if r["offer"] == 0]
    checks = json.loads(LEVER.read_bytes())
    assert pins[str(cycle.PREFIX)] == checks["pins"][str(cycle.PREFIX)]
    rows = []
    for r, known in zip(leases, checks["rows"], strict=True):
        assert r["seed"] == known["seed"]
        p = np.asarray(r["params"])
        periods = [assess(p, s) for s in known["rows"]]
        rows.append(dict(seed=r["seed"], roll=patch.roll_lever(p), periods=periods))
        for rad in ("0.05", "0.076"):
            print(r["seed"], rad, [max((round(v["radii"][rad][k], 4), v["period"]) for v in periods)
                                   for k in ("exact", "window")], process_time()-start, flush=True)
    data = dict(pins=pins, rows=rows, cpu=process_time()-start)
    with (ROOT/"results.json").open("x") as f:
        json.dump(data, f, default=lambda x:x.tolist(), allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
