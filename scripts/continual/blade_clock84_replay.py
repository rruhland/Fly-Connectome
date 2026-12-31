"""CL2084. Optical comparison under fixed, recorded pitch.
The in-memory extension below leaves historical source and interfaces untouched.
"""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import ctypes as ct
import json
import time

import numpy as np

from . import desk_fit48 as grid
from .blade_clock84 import ROOT, NAMES, CPP, ARRAY, compile_source

COURT = CPP.with_name("field_court.cpp")
MIRROR = CPP.with_name("paddle_mirror.cpp")
INDEX = grid.ROOT / "selection.json"
PIN = "bc98162aa169d36f133de02c6f2f6f5310bdd55fb3b88b6bf8e986a559d8b356"
PLAN = "99448aaf20b3ff6128a7f315521e29a3ebde7506f26700e131ed0b6b9c32bb30"
NATIVE = ("legacy",) + NAMES
FIELDS = ("cost", "joint", "horizontal", "vertical", "first_ms", "second_ms")
C = grid.c


def sources():
    if (sha256(INDEX.read_bytes()).hexdigest() != PIN
            or sha256((ROOT / "PROTOCOL.md").read_bytes()).hexdigest() != PLAN):
        raise ValueError("Plan or source mismatch")
    selection = json.loads(INDEX.read_bytes())
    for path, expected in selection["pins"].items():
        if sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Wrong source {path}")
    return selection


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Simulation source changed")
    return source.replace(old, new)


@lru_cache(maxsize=1)
def library():
    sources()
    # Extend only the measured-motion replay. One blade state per lane lives
    # for the whole replay. The unmodified law runs when kind is minus one.
    court = once(COURT.read_text(), "double* samples, bool dense)",
                 "double* samples, bool dense, int kind=-1, blade84::Clock* tool=nullptr)")
    court = once(court, "for(auto& mode:modes)", "if(kind<0)for(auto& mode:modes)")
    court = once(court, "V next=base+n*flex;", """
            V next=base+n*flex;
            if(kind>=0) {
                auto shift=tool->advance(blade84::models[kind],speed,dt);
                double length=std::hypot(n[0],n[2]);
                V along{-n[1]*n[0]/length,length,-n[1]*n[2]/length};
                flex=shift.normal;
                next=base+n*flex+along*shift.along;
                n=n*std::cos(shift.angle)-along*std::sin(shift.angle);
            }
    """)
    mirror = once(MIRROR.read_text(), '#include "field_court.cpp"', court)
    mirror = once(mirror, 'extern "C" void observed(', "void observed84(")
    mirror = once(mirror, "double* output)", "double* output,int kind)")
    mirror = once(mirror, "auto& lane=lanes[i];", "auto& lane=lanes[i]; blade84::Clock tool;")
    mirror = once(mirror, "output+26*22*t,true);", "output+26*22*t,true,kind,&tool);")
    lib = compile_source('#include "blade_clock84.hpp"\n' + mirror +
                         '\n#define CL2084_MIRROR\n' + CPP.read_text())
    mem = np.ctypeslib.ndpointer(dtype=np.uint8, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
    lib.b84_mirror.argtypes = [mem, ARRAY, ct.c_int, ct.c_int, ARRAY, ct.c_int]
    lib.lane_bytes.argtypes = []
    if lib.lane_bytes() != C.runtime().lane_bytes():
        raise ValueError("Incompatible court")
    return lib


def play(params, q, name):
    simulator = C.Court(params)
    if (np.any(params[:, 110:115]) or np.any(params[:, 107]) or
            q.ndim != 2 or q.shape[1] != 3 or not len(q) or not np.isfinite(q).all()):
        raise ValueError("Expected measured pitch from stationary Ready")
    x = np.require(np.broadcast_to(q, (len(params), *q.shape)), dtype=float, requirements="CA")
    result = np.empty((len(params), len(q) * 22 + 1, 26))
    result[:, 0] = simulator.start
    samples = np.empty((len(params), len(q)*22, 26))
    if library().b84_mirror(simulator._data, x, len(x), len(q), samples, NATIVE.index(name)-1):
        raise ValueError("Outside local blade simulation")
    result[:, 1:] = samples
    return result


def score(xs, images, q, incoming, name):
    """Original CL2048 criteria, requiring both observations and both lows."""
    p = grid.parameters(xs, incoming[:, 0], incoming[:, 1])
    lo, hi = images.lows()
    observed = np.arange(lo, hi+1)
    observed = observed[np.isfinite(images.xy[observed]).all(1)]
    t = (images.stamp_ms[observed] - xs[:, :1]) * .001
    path = play(p, q[:int(np.ceil((t.max()+.120)*30))], name)
    clock = path[0, :, C.TIME]
    ready = np.sum(p[:, 115:118] * p[:, 121:124], axis=1) > .026

    def project(field):
        return grid.source.lens().project(grid.sample(clock, path[:, :, field], t))

    support = ((grid.sample(clock, path[:, :, C.LIVE, None], t)[:, :, 0] > .999999)
               & (t >= 0) & (t <= clock[-1]) & ready[:, None])
    xy = ((project(C.BALL) - project(C.FACE)) * [1., -1.] /
          (xs[:, 1, None, None] * grid.source.radius(1.)))
    distance = np.where(support[:, :, None], abs(xy-images.xy[observed]), 4.)
    error = distance.mean(1)
    hits = (path[:, :, C.CLOSING] > 0) & ready[:, None]
    hit_number = np.cumsum(hits, axis=1)
    indices = np.stack([np.argmax(hit_number == k, axis=1) for k in (1, 2)], axis=1)
    mismatch = np.minimum(120., abs(clock[indices] - t[:, [0, -1]]) * 1000.)
    mismatch[indices == 0] = 120.
    matches = support.all(1) & (error <= 1.).all(1) & (mismatch <= 40.).all(1)
    cost = np.minimum(4., distance).mean((1, 2)) + mismatch.mean(1)/40.
    return np.column_stack([cost, matches, error, mismatch])


def assess(name, xs, incoming, recordings):
    result = []
    for j, (frame, q) in enumerate(recordings):
        parts = [score(xs[i:i+128], frame, q, incoming[i:i+128, j], name)
                 for i in range(0, len(xs), 128)]
        result.append(np.vstack(parts))
    return np.stack(result, axis=1)


def report(data, selection):
    def section(rows):
        means = rows.mean(0)
        means[1] = rows[:, 1].sum()
        return dict(zip(FIELDS, means.tolist(), strict=True))

    assert np.isfinite(data).all()
    chosen = np.argmin(data[:, :, :4, 0].mean(2), axis=1)
    frozen = data[np.arange(len(chosen)), chosen]
    summaries = {}
    for k, name in enumerate(NATIVE):
        future = frozen[k, 4:]
        comparisons = {}
        for ref in ("legacy", "rigid"):
            previous = frozen[NATIVE.index(ref), 4:]
            d = previous[:, 0] - future[:, 0]
            displaced = (previous[:, 1] > future[:, 1])
            advantage = float(d.mean()/previous[:, 0].mean())
            comparisons[ref] = dict(relative_gain=advantage, omitted_margin=float((d.sum()-max(d))/3.),
                                    gained=(55 + np.flatnonzero(previous[:, 1] < future[:, 1])).tolist(),
                                    displaced=(55 + np.flatnonzero(displaced)).tolist(),
                                    passes=bool(advantage >= .1 and not displaced.any() and d.sum() > max(d)))
        summaries[name] = dict(chosen=int(chosen[k]), earlier=section(frozen[k, :4]),
                               later=section(future), per_record=frozen[k].tolist(),
                               comparisons=comparisons, fixed={i:section(data[k, i, 4:]) for i in selection["chosen"]},
                               passed=all(r["passes"] for r in comparisons.values()))
    return summaries


def save(name, obj):
    path = ROOT / name
    text = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != text:
            raise ValueError(f"Reproduction disagrees with {path}")
    else:
        with path.open("x") as f:
            f.write(text)


def run():
    start = time.process_time()
    selection = sources()
    with np.load(grid.ROOT / "fit.npz") as archive:
        xs, incoming = archive["candidates"], archive["incoming"]
        baseline = archive["measurements"][:, :, [grid.OBS.index(k) for k in FIELDS]]
    obs = grid.observations()
    assert list(obs) == list(range(51, 59))
    results = []
    for name in NATIVE:
        rows = assess(name, xs, incoming, list(obs.values()))
        if name == "legacy":
            np.testing.assert_allclose(rows, baseline, rtol=0., atol=1.e-10)
        results.append(rows)
        print(name, round(time.process_time()-start, 3), flush=True)
    data = np.stack(results)
    np.testing.assert_array_equal(data[NATIVE.index("strong")], data[NATIVE.index("blade_only")])
    summary = report(data, selection)
    assert summary["legacy"]["chosen"] == selection["best"]
    save("optical.json", dict(fields=FIELDS, index_sha256=PIN, protocol_sha256=PLAN,
                              baseline_max=float(abs(results[0]-baseline).max()),
                              shapes=list(data.shape), models=summary))
    print("Replay CPU seconds", round(time.process_time()-start, 3))


if __name__ == "__main__":
    run()
