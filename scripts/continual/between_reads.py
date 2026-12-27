"""CL1746. Offline arm variants with identical encoders at the control reads."""
from contextlib import contextmanager
import ctypes as ct
import gzip
from hashlib import sha256
import json
from pathlib import Path
import resource
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from . import between_reads_score as score

ARCHIVE = Path("artifacts/cl1741_timing_margin/results.json.gz")
ARCHIVE_HASH = "341ba279a86644019d5ac770f7f611b761cb44da3b77fd9cc8356bd711aa80c8"
ROOT = score.ROOT

# Only q and mid enter the monotone warps. At .21 the just issued write can
# influence the outgoing slope. The pre-existing disturbance is added later.
INTERVAL = """
            if(shape && f<.96){
                for(int i=1;i<=3;i++){
                    if(shape<=2){
                        const double x=f/.96;
                        a[i]+=(shape==1?1.:-1.)*(mid[i]-q[i])*x*x*(1-x)*(1-x);
                    }else if(f>.21){
                        const double x=(f-.21)/.75;
                        const double dv=(end[i]-mid[i])/.04-(mid[i]-q[i])/.96;
                        a[i]+=.75*dv*x*x*(x-1);
                    }
                }
            }
"""
# Take a second pass for motion independent of ball lifetime. Retain the two
# internal integration splits but report exactly twenty uniform samples.
TRACE = """
            if(trace){
                if(k!=5 && k!=21){
                    int at=20*j+k-(k>5)-(k>21);
                    for(int i=0;i<5;i++) trace[8*at+i]=(a[i]-s.ready[i])/rad;
                    for(int i=0;i<3;i++) trace[8*at+5+i]=1000*next[i];
                }
                continue;
            }
"""
START = """
    if(trace){
        for(int i=0;i<5;i++) trace[i]=(q[i]-s.ready[i])/rad;
        for(int i=0;i<3;i++) trace[i+5]=1000*face[i];
    }
"""
CALL = """
extern "C" void evaluate(const double* params,const double* u,int len,int shape,
                         int trace,double* out){
    Setup s;
    __builtin_memcpy(&s,params,sizeof(Setup));
    simulate(s,u,len,out,16,shape,trace?out:nullptr);
}
"""


def source(original):
    changes = {
        "double* hits,int limit)": "double* hits,int limit,int shape,double* trace)",
        "for(int j=0;j<len;j++){": START + "for(int j=0;j<len;j++){",
        "const double age=": INTERVAL + "const double age=",
        "double gap0=": TRACE + "double gap0=",
    }
    body, sep, _ = original.partition('extern "C" void impact(')
    assert sep
    for key, replacement in changes.items():
        assert body.count(key) == 1, key
        body = body.replace(key, replacement)
    return body + CALL


@contextmanager
def runtime():
    from . import sliding_impact as fork

    with TemporaryDirectory() as directory:
        path = Path(directory) / "between.so"
        subprocess.run(["c++", "-O3", "-std=c++17", "-ffp-contract=off", "-shared", "-fPIC",
                        "-x", "c++", "-", "-o", str(path)], input=source(fork.source()),
                       text=True, check=True)
        fn = ct.CDLL(str(path)).evaluate
        vec = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        fn.argtypes = [vec, vec, ct.c_int, ct.c_int, ct.c_int, vec]
        fn.restype = None

        def simulate(params, commands, path, trace=False):
            p, u = (np.ascontiguousarray(x, dtype=np.float64) for x in (params, commands))
            if (p.shape != (142,) or u.ndim != 2 or u.shape[1] != 5 or not len(u)
                    or not np.isfinite(p).all() or not np.isfinite(u).all()
                    or np.any(np.diff(p[58:106:4]) <= 0) or p[58] != 0 or p[-1] < 0):
                raise ValueError("Invalid offline branch")
            out = np.full((20*len(u)+1, 8), np.nan) if trace else np.zeros((16, 5))
            fn(p, u, len(u), score.PATHS.index(path), int(bool(trace)), out)
            if not np.isfinite(out).all():
                raise ArithmeticError("Incomplete simulation")
            return out

        yield simulate


def load_archive():
    data = ARCHIVE.read_bytes()
    if sha256(data).hexdigest() != ARCHIVE_HASH:
        raise ValueError("Expected the archived CL1741 histories")
    return json.loads(gzip.decompress(data))["rows"]


def evaluate(simulate, actor):
    from . import drop_timing, motion_alternative as plant, repeat_cause

    film = actor["film"]
    p = np.array(film["params"])
    u = np.array(film["tape"], float)
    start, stop = film["start"], film["stop"]
    expired = actor["stop"] is not None
    limit = (stop + p[107])/30
    assert actor["limit"] == limit and expired == (stop < len(u))
    extra = max(0, stop + 15 - len(u)) if expired else 0
    extended = np.pad(u, ((0, extra), (0, 0)), mode="edge")
    assert np.all(extended[stop:] == u[stop-1])
    row = dict(start=start, stop=stop if expired else None, extra=extra, motion={}, trials={})
    if start is not None:
        row["issued"] = score.movement(plant.STEP*u[start-1:stop], 30)

    for stress, multiplier in zip(score.STRESS, (1, 0, -1), strict=True):
        r = p.copy()
        r[106] *= multiplier
        expected = plant.measured(r, extended)
        shifted = [drop_timing.desynchronize(r, k) for k in range(-6, 7)]
        trials = row["trials"][stress] = {}
        for path in score.PATHS:
            h = np.stack([simulate(v, u, path) for v in shifted])
            dense = simulate(r, extended, path, trace=True)
            error = float(np.max(abs(dense[::20, :5]-expected)))
            assert error < 1e-9
            if path == "base":
                base = dense
            else:
                np.testing.assert_array_equal(base[::20, :5], dense[::20, :5])
            grades = {key: repeat_cause.counts(h, limit, mm).tolist()
                      for key, mm in (("hits", 45), ("high", 50))}
            active = h[6, h[6, :, 3] > 0]
            if stress == "native" and path == "base":
                target = np.array(film["expected"]).reshape(-1, 5)
                np.testing.assert_allclose(active, target, atol=1e-7, rtol=0)
                row["contact_error"] = float(abs(active-target).max(initial=0))
                assert all(grades[k] == actor[k] for k in grades)
            if start is None:
                assert not any(grades["hits"])
            trials[path] = dict(**grades, error=error)
            if stress == "native":
                trials[path]["contacts"] = np.round(active[:5], 8).tolist()
                if start is not None:
                    if path == "base":
                        row["sampled"] = score.movement(base[20*start:20*stop+1:20, :5], 30)
                    row["motion"][path] = score.measure(dense, base, start, stop, expired)
    return row


def cpu():
    return sum(r.ru_utime+r.ru_stime for r in
               map(resource.getrusage, (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)))


def main():
    from . import drop_timing, motion_alternative, repeat_cause, sliding_impact as fork

    archive = load_archive()
    files = [ROOT/"PROTOCOL.md", ARCHIVE, Path(__file__), fork.CONTACT, fork.sim.CPP,
             *(Path(m.__file__) for m in (score, score.motion, drop_timing, motion_alternative,
                                         repeat_cause, fork, fork.sim))]
    rows = []
    with runtime() as simulate:
        for roster, cases in archive.items():
            for r in cases:
                for name in score.actors(roster):
                    assert r[name]["film"]["seed"] == r["seed"]
                    rows.append(dict(roster=roster, player=name, group=r["group"],
                                     seed=r["seed"], offer=r["offer"], level=r["level"],
                                     **evaluate(simulate, r[name])))
            print(roster, len(rows), round(cpu(), 2), flush=True)
    summary = score.summarize(rows)
    data = dict(rows=rows, summary=summary, cpu=cpu(), pins=repeat_cause.pins(files))
    with (ROOT/"results.json.gz").open("xb") as f:
        f.write(gzip.compress(json.dumps(data, allow_nan=False, separators=(",", ":")).encode(),
                              mtime=0))
    print("CPU", data["cpu"])


if __name__ == "__main__":
    main()
