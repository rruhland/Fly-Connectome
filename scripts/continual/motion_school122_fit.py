"""Offline acquisition and practice. Evaluation field state is never imported here."""
import ctypes as ct
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import motion_school122 as body, face_lesson96_bank as fast
from . import echo_rate_sources as data, rebound_practice107_bank as patcher
from .face_lesson96_bank import bank, rig

ROOT = Path("artifacts/cl2122_motion_school")
PRIOR = Path("artifacts/cl1985_echo_rate/results.json.gz")
PLAN = ROOT/"PROTOCOL.md"
FIT = ROOT/"weights.json"
W = 36
FAMILIES = ("table", "older", "slow", "fast", "coupled", "late")
SEED = 2122000


def pin(paths):
    cwd = Path.cwd()
    return {str(p.resolve().relative_to(cwd)): sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)}


@lru_cache(maxsize=1)
def table():
    return np.asarray(json.load(gzip.open(PRIOR))["acquired"]["response_table"])[:, :9]


@lru_cache(maxsize=1)
def records():
    paths = []
    for t, ack, q, u in data.target():
        paths.append(body.Pathway(tuple(t), tuple(map(tuple, q)), tuple(ack), tuple(map(tuple, u))))
    assert len(paths) == 18
    return paths


def start(role):
    if role not in body.MODES:
        raise ValueError("unknown role")
    mirror = body.Mirror(table() if role != "cold" else np.zeros((3, 9)))
    if role in ("calibrated", "static"):
        for path in records()[:10]:
            mirror.measure(path, learn=True)
    return mirror


def readbacks():
    runs = {}
    for role in ("table", "cold", "wrong", "earlier", "static"):
        model = start(role)
        errors = []
        for i, path in enumerate(records()):
            if role == "static" and i < 10:
                continue
            est = model.measure(path, learn=role not in ("earlier", "static"), wrong=role == "wrong")
            if i >= 10:
                turn, sign = -100, np.zeros(3)
                for j, (p, u, v) in enumerate(zip(est, path.issued, path.positions[1:], strict=True)):
                    delta = np.array(u) - (path.issued[j-1] if j else 0.)
                    if (sign*delta < 0).any():
                        turn = j
                    sign = np.where(delta != 0, delta, sign)
                    errors.append([i+41, j, j-turn < 4, not delta.any(), *abs(np.array(v)-p)])
        e = np.asarray(errors)
        def report(mask):
            a = e[mask, 4:]
            return dict(n=len(a), mae=a.mean(), axes=a.mean(axis=0).tolist(), max=a.max())
        runs[role] = dict(all=report(e[:, 0] > 0), turned=report(e[:, 2] > 0),
                          held=report(e[:, 3] > 0), early=report(e[:, 1] < 5),
                          each=[report(e[:, 0] == i) for i in range(51, 59)])
    return runs


@lru_cache(maxsize=1)
def native():
    # Reuse the tested angular law with the CL2107 operation order correction
    # and the original descent cue. A correction changes only the linear prior.
    text = fast.CPP.read_text()
    hpp = fast.CPP.with_suffix(".hpp").read_text()
    once = patcher.replace
    hpp = once(hpp, "1.2*b*s[2]+1.4*x*s[3]+1.1*std::abs(x)*s[5]",
               "(1.2*s[2])*b+(1.4*s[3])*x+(1.1*s[5])*std::abs(x)")
    hpp = once(hpp, '#pragma once', '')
    text = once(text, '#include "face_lesson96.hpp"', hpp)
    text = once(text, "Drive brain{};", """Drive brain{};
    double tuned[106];
    std::copy(prior,prior+106,tuned);
    for(int j=0;j<36;j++)tuned[j]+=w[j];""")
    text = once(text, "w+k*width", "w+k*36")
    text = once(text, "change=brain.delta(w,learn,mode,eye.h,eye.v,eye.y,eye.stamp,fresh,ref,rate,q,dq);", "")
    text = once(text, "u=brain.issue(prior,", "u=brain.issue(tuned,")
    grade = bank.CPP.read_text().split("struct Grade {", 1)[1].split("void run(", 1)[0]
    src = rig.source()+"""
namespace practice65 {
constexpr int steps=50,outputs=15;
struct Grade {"""+grade+"}\n"+text
    fn = rig.blade.compile_source(src).face96_trials
    vec = rig.blade.ARRAY
    fn.argtypes = [vec, vec, ct.c_int, vec, vec, vec, vec, ct.c_int, ct.c_int, ct.c_int,
                   vec, ct.c_void_p, ct.c_void_p]
    fn.restype = ct.c_int
    return fn


def trial(draw, weights, prior=None, trace=False):
    function = native()
    base = fast.prior() if prior is None else np.require(prior, dtype=float, requirements="AC")
    if base.shape != (106,) or not np.isfinite(base).all():
        raise ValueError("unexpected motor")
    with patch.multiple(fast, native=lambda: function, prior=lambda: base, W=W):
        return fast.run(draw, weights, "frozen", trace)


def course(seed, groups, offers, *, law=None, pulse=None, delay=0.):
    d = fast.create(seed, groups, offers)
    assert (pulse is None) != (law is None)
    # Use the original flexible mount with camera age, drop and ball variation.
    d.config[:, 2] = -1
    if pulse is not None:
        d.config[:, 0] = 0
        d.config[:, 1] = .007602
        d.k[:] = pulse
    else:
        d.config[:, 0] = 1
        d.config[:, 3:] = law
        d.config[:, 1] = delay
    return d


def objective(out):
    return (out[..., 0]+.50*(out[..., 1] >= 2)+.55*(out[..., 1] >= 3)
            +.7*np.clip((np.minimum(out[..., 10], out[..., 12])-.005)/.05, 0., 1.)
            -.45*out[..., 5]).mean(axis=(1, 2))


def setup(name):
    if name in ("coupled", "late"):
        return dict(law=rig.body.bodies()["omit_43"], delay=.0076 if name == "coupled" else .022)
    mirror = start("table" if name == "table" else "calibrated")
    shift = {"slow": -.64, "fast": .50}.get(name, 0.)
    return dict(pulse=mirror.kernels(shift))


def fit(index):
    preset = setup(FAMILIES[index])
    base = SEED + 100*index
    es = bank.es.Population(np.zeros(W), np.random.default_rng([base, 7]), 1.12, 16)
    logs = []
    for tick in range(96):
        d = course(base+tick, 16, 1, **preset)
        w = np.vstack((es.proposals(), es.mean, np.zeros(W)))
        y = trial(d, w)
        score = objective(y)
        es.update(score[:-2])
        logs.append([*score[-2:], score[:-2].max(), es.scale,
                     *(int((row[..., 1] >= h).sum()) for h in (1, 2, 3) for row in y[-2:])])
    return es.mean.tolist(), np.asarray(logs).reshape(6, 16, -1).sum(axis=1).tolist()


def sources():
    return fast.sources() | {Path(__file__), Path(body.__file__), Path(data.__file__),
        Path(patcher.__file__), Path(bank.es.__file__), PRIOR, PLAN,
        Path(body.__file__).with_name("body_mirror.py")}


def write(path, data):
    raw = json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+"\n"
    if path.exists():
        old = json.loads(path.read_bytes())
        check = json.loads(raw)
        old.pop("cpu", None)
        check.pop("cpu", None)
        assert old == check, path
    else:
        path.write_text(raw)


def main():
    t = process_time()
    pins = pin(sources())
    fits = {}
    for j, key in enumerate(FAMILIES):
        w, trace = fit(j)
        fits[key] = dict(weights=w, trace=trace)
        print(key, round(process_time()-t, 2), np.array(trace)[:, 4:].sum(axis=0), flush=True)
    write(FIT, dict(fits=fits, recorded=readbacks(), pins=pins, cpu=process_time()-t))


if __name__ == "__main__":
    main()
