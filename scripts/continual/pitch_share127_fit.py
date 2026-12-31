"""Accelerated training on hypothetical coupled arms with delayed optical samples."""
from functools import lru_cache
from pathlib import Path
from time import process_time
import ctypes as ct
import json
import sys

import numpy as np

from . import pitch_share127 as motor, motion_school122_fit as src
from .motion_school122_fit import fast, rig, bank, patcher

ROOT = Path("artifacts/cl2127_pitch_share")
HEAD = Path(motor.__file__).with_suffix(".hpp")
LEVELS = (1, 2, 3, 4, 8)
WIDTH = 23
W = 48
SEED = 2127000


def pins():
    return src.pin(fast.sources() | {Path(__file__), HEAD, Path(motor.__file__),
        Path(src.__file__), Path(patcher.__file__), ROOT/"PROTOCOL.md", ROOT/"PILOT.md"})


def body():
    one = patcher.replace
    code = patcher.body()
    begin = code.index("                    if(v<-.52)down=noise[1];")
    end = code.index("                        active=locked=true;", begin)
    code = code[:begin]+"""                    if(!expired && !locked && v<-.45 && depth<noise[5] && dt<=.070)
"""+code[end:]
    code = one(code, "double r=change[i];", "double r=0.;")
    code = one(code, "for(int j=0;j<12;j++)r+=base[i*12+j]*f[j];", """
            r+=base[i*12]+change[i];
            for(int j=1;j<12;j++)r+=base[i*12+j]*f[j];""")
    code = one(code, "namespace lab96 {", HEAD.read_text()+"\nnamespace lab96 {")
    code = one(code, "Drive brain{};", """
    Drive brain{};
    pitch127::History reaction{};
    double turns=0.,hold=0.,reversals=0.,elbows=0.,wrists=0.;""")
    code = one(code, "brain.delta(w,learn,mode,eye.h,eye.v,eye.y,eye.stamp,fresh,ref,rate,q,dq)",
               "reaction.command(w,eye.h,eye.v,ref,rate,q,dq,learn,mode)")
    code = one(code, "effort+=speed*speed;", """
                effort+=speed*speed;
                if(speed*dq[k]<0.) {
                    turns++;
                    if(std::min(std::abs(speed),std::abs(dq[k]))>=2.){
                        if(k==0)reversals++;
                        if(k==1)elbows++;
                        if(k==2)wrists++;
                    }
                }
                if(eye.expired)hold+=std::abs(speed);""")
    code = one(code, "if(mode!=1 && mode!=2)saved=learn;", """
    double extra[]={rough,effort,turns,hold,reversals,elbows,wrists,score.energy};
    std::copy(extra,extra+8,out+15);
    if(mode!=1 && mode!=2)saved=learn;""")
    return one(code, "out+dest*outputs", f"out+dest*{WIDTH}")


@lru_cache(maxsize=1)
def native():
    fn = rig.blade.compile_source(body()).face96_trials
    vec = rig.blade.ARRAY
    fn.argtypes = [vec, vec, ct.c_int, vec, vec, vec, vec, ct.c_int, ct.c_int, ct.c_int,
                   vec, ct.c_void_p, ct.c_void_p]
    fn.restype = ct.c_int
    return fn


def run(d, weights, mode="carry", trace=False):
    w = np.atleast_2d(weights)
    g, f = d.p.shape[:2]
    args = [np.require(v, dtype=float, requirements="AC") for v in (w, d.p, d.k, d.config, d.lens)]
    if (not g or not f or not len(w) or w.shape != (len(w), W) or d.p.shape != (g, f, 192)
        or d.k.shape != (g, 3, 3, 11) or d.config.shape != (g, 30)
        or d.lens.shape != (g, f, fast.N, 7) or not all(np.isfinite(x).all() for x in args)
        or np.any(d.lens[..., 0] < 0.) or np.any(d.lens[..., 0] > 60.)
        or np.any((d.lens[..., 0] > 0) & (d.lens[..., 1]+.00481 > np.arange(fast.N)/30.))):
        raise ValueError("invalid practice inputs")
    shape = (len(w), g, f)
    out = np.empty((*shape, WIDTH))
    tape = np.empty((*shape, fast.N, 26)) if trace else None
    memory = np.empty((*shape, 10)) if trace else None
    if native()(fast.prior(), args[0], len(w), *args[1:], g, f, fast.MODES.index(mode),
                out, tape.ctypes.data if trace else None, memory.ctypes.data if trace else None):
        raise ValueError("outside the training field")
    if not np.isfinite(out).all():
        raise ArithmeticError("invalid movement")
    return (out, tape, memory) if trace else out


def draw(seed, rooms=8, offers=3, test=False):
    d = fast.create(seed, rooms, offers, 1., test)
    rng = np.random.default_rng([seed, 127])
    for i, row in enumerate(d.config):
        law = rig.body.bodies()["omit_"+str(rng.integers(41, 46)+(5 if test else 0))].copy()
        if i % 4 == 0:
            law[7] = rng.uniform(-.35, .20)
        elif i % 4 == 2:
            law[7] = rng.uniform(.56, .85)
        law[[1, 9, 17]] *= rng.uniform(.85, 1.15, 3)
        row[:3] = [1., rng.uniform(.005, .019), -1 if i % 3 else 2]
        row[3:] = law
    return d


def utility(y):
    run = y[..., 1]
    earned = (.85*(run >= 1)+3.*(run >= 2)+4.*(run >= 3)+1.9*np.maximum(run-3., 0.)+
              .18*y[..., 2]+.20*y[..., 3]+.78*y[..., 4])
    smooth = np.sqrt(y[..., 15]/(y[..., 16]+45.))
    lost = (run == 0) & (run[-1] > 0)
    return (earned-1.3*lost-.70*smooth-.00016*y[..., 15]-.22*y[..., 19]
            -.025*y[..., 17]-.014*y[..., 18]-.80*y[..., 5])


def scores(y):
    return [int((y[..., 1] >= k).sum()) for k in LEVELS]


def train():
    t = process_time()
    out = ROOT/"pilot.npz"
    es = bank.es.Population(np.zeros(W), np.random.default_rng([SEED, 127]), .62, 18)
    history = []
    for epoch in range(80):
        d = draw(SEED+epoch)
        y = run(d, np.vstack((es.proposals(), es.mean, np.zeros(W))))
        rank = utility(y).mean(axis=(1, 2))
        history.append([*rank[-2:], max(rank[:-2]), es.scale, *scores(y[-2]), *scores(y[-1])])
        es.update(rank[:-2])
        if (epoch+1) % 20 == 0:
            print(epoch+1, np.round(np.sum(history[-20:], axis=0), 2), process_time()-t, flush=True)
    records = []
    for i in range(8):
        d = draw(SEED+300+i, 12, 8, True)
        w = es.mean
        lifted = np.r_[w[:24], np.zeros(24)]
        a = run(d, [w, lifted, w-lifted, 2*lifted-w, w*0])
        rows = [*a, *(run(d, w, mode)[0] for mode in fast.MODES[1:])]
        assert np.array_equal(rows[0][:, 0], rows[5][:, 0])
        records.append(rows)
    test = np.concatenate(records, axis=1)
    for row in test:
        print(scores(row), np.round(row[..., 15:].mean(axis=(0, 1)), 2))
    with out.open("xb") as f:
        np.savez_compressed(f, pins=json.dumps(pins()), weights=es.mean, history=history,
                            test=test, cpu=process_time()-t)


if __name__ == "__main__":
    train()
