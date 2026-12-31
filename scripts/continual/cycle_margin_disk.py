"""CL2027. Free disk responses to already selected offline vertical examples."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import process_time
import numpy as np

from . import cycle_margin_flight as flight
from .cycle_margin_replay import c, commands, load, model, motion, save


@lru_cache(maxsize=1)
def runtime():
    with TemporaryDirectory() as folder:
        dll = Path(folder)/"release.so"
        subprocess.run(["c++",*c.FLAGS,str(Path(__file__).with_suffix(".cpp")),"-o",str(dll)],check=True)
        lib = ct.CDLL(str(dll))
    vector = np.ctypeslib.ndpointer(dtype=np.float64,flags=("C_CONTIGUOUS","ALIGNED"))
    lib.release.argtypes = [vector,vector,ct.c_int,ct.c_int,ct.c_int,vector]
    lib.release.restype = None
    return lib


def release(p,tape,before,steps,ball=True):
    p = np.require(p,dtype=float,requirements=["C","A"])
    tape = np.require(tape,dtype=float,requirements=["C","A"])
    if (before<0 or steps<=0 or before+steps>len(tape) or p.shape!=(192,)
            or tape.shape!=(len(tape),5) or not np.isfinite(tape).all() or not np.isfinite(p).all()):
        raise ValueError("Expected a single release and full tape")
    out = np.empty((steps*22,26))
    runtime().release(p,tape,before,steps,int(ball),out)
    return out


def score(samples):
    hits = c.contacts(samples)
    indices = np.flatnonzero(samples[:,c.CLOSING]>0.)
    lost = np.flatnonzero(samples[:,c.LIVE]==0.)
    end = lost[0] if len(lost) else len(samples)-1
    relative = samples[:,c.BALL]-samples[:,c.FACE]
    normal = samples[:,c.NORMAL]
    dot = (relative*normal).sum(axis=1)
    separation = dot-.026
    radius = np.linalg.norm(relative[end]-normal[end]*dot[end])
    outcome = ("edge" if radius>.076 else "lost") if len(lost) else "live"
    clearance = [separation[i:j+1].max() for i,j in zip(indices,np.r_[indices[1:],end])]
    arcs = np.column_stack([hits,clearance,samples[indices,c.VELOCITY]])
    scores = {}
    for key,height,gap in (("rise",.045,0.),("both",.045,.045),("strict",.050,.050)):
        good = (arcs[:,0]>.05)&(arcs[:,1]>=height)&(arcs[:,7]>=gap)
        scores[key] = int(np.cumprod(good[1:]).sum())
        scores["first_"+key] = bool(len(good) and good[0])
    return dict(**scores,hits=arcs,outcome=outcome,last_radius=radius)


def run(variant,tool,body,law,rates,phase,*,offset=0,bias=0.,anchor=.62,nominal=False):
    p = model.setup(tool,model.BODIES.index(body),variant)
    p[109] = flight.demand(6,law)["e"]
    if law=="combined":
        p[109] = .62
        p[143],p[142] = flight.laws.damping()
        if anchor!=.62:
            p[109] = anchor
            e = anchor+(1.+anchor)*p[143]
            def equation(b):
                return np.log1p(-b*e)+b*e-np.log1p(b)+b
            p[142] = flight.brentq(equation,.001,.999/e)/2
    else:
        p[142:144] = 0.
    assert p[107]==0 and p[141]>0 and not p[138:141].any()
    n = len(rates)
    tape = commands(rates,offset)
    tape = np.vstack([tape,np.tile(tape[-n:],(16,1))])
    target = 18+((180+n-1)//n+1)*n+.96+30.*phase
    start = int(target)-n//2
    steps = int(np.ceil(target))-start+12*n
    zero = release(p,tape,start,steps,ball=False)
    centers = zero[:,c.FACE]+zero[:,c.NORMAL]*.026
    center = np.array([np.interp(target/30.,zero[:,c.TIME],axis) for axis in centers.T])
    speed = flight.GRAVITY*n/60.
    trials = []
    for ms in ((0,) if nominal else flight.OFFSETS):
        dt = (target-start)/30.+.001*ms
        p[115:118] = center
        p[117] += dt*(speed-.5*flight.GRAVITY*dt)
        p[120] = flight.GRAVITY*dt-speed
        p[116] += bias
        for sign in ((0,) if nominal else (-1,0,1)):
            p[106] = sign
            samples = release(p,tape,start,steps)
            if not sign:
                np.testing.assert_array_equal(samples[:,1:12],zero[:,1:12])
            data = score(samples)
            measured = motion(samples[21::22,c.Q][None],n)
            trials.append(dict(data,ms=ms,sign=sign,initial=p[115:121].copy(),measured=measured))
    return dict(variant=variant,tool=tool,body=body,law=law,n=n,rates=rates,phase=phase,mu=p[141],
                offset=offset,bias=bias,anchor=anchor if law=="combined" else None,
                start=start,target=target,center=center,issued=motion(tape[None],n),trials=trials)


def cases():
    for variant,rows in load("flight.json.gz")["panels"].items():
        screen = load(variant+".json.gz")["rows"]
        for row in rows:
            i,b = row["tool"],row["body"]
            group = next(r["results"] for r in screen if r["tool"]==i and r["body"]==b)
            for law,case in row["cases"].items():
                if case:
                    x = case["selected"]
                    rates = next(r[x["source"]] for r in group if r["period"]==x["n"])
                    yield "flight",variant,i,b,law,np.asarray(rates),x["phase"]
    for r in load("slope.json.gz")["rows"]:
        if r["stable"]:
            assert r["variant"]=="faster"
            for variant in ("faster","desk"):
                yield "slope",variant,r["tool"],r["body"],"combined",np.asarray(r["rates"]),r["selected"]["phase"]


def main():
    start = process_time()
    rows = []
    for source,*args in cases():
        row = run(*args)
        rows.append(dict(row,source=source))
        t = row["trials"]
        print(source,*args[:4],row["n"],max(s["both"] for s in t),sum(s["both"]>=2 for s in t),
              sum(s["outcome"]=="edge" for s in t),round(process_time()-start,2),flush=True)
    save("disk.json.gz",dict(rows=rows,cpu=process_time()-start,offsets=flight.OFFSETS))


if __name__=="__main__":
    main()
