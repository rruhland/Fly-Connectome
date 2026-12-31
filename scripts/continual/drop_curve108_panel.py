"""CL2108 locked passive panels including drag, depth confounds and unseen materials."""
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time
from unittest.mock import patch
import json
import sys

import numpy as np

from . import drop_curve108_sim as sim, drop_curve108 as reader
from .drop_curve108_sim import ROOT, pin, court, laws

PLAN = ROOT/"VALIDATION.md"
LOCK = ROOT/"manifest.json"
NAMES = ("nominal","adverse","linear","reverse","toward","away","shifted","miss","hold")
DEFAULT = court.Court
COMPILE = court.runtime.__wrapped__


@lru_cache(maxsize=1)
def runtime():
    def once(code,a,b):
        assert code.count(a)==1
        return code.replace(a,b)
    # No commands. The otherwise unused disturbance sign slot carries k in 1/m.
    src = once(court.CPP.read_text(),"if(gravity)v[2]-=9.81/600;", """
            if(gravity){
                v=v*(1.-s.sign*sqrt(dot(v,v))/600.);
                v[2]-=9.81/600;
            }""")
    src = once(src,"if (b>0) {","""if (cfg.damping>=1.5) {
                        material=std::clamp(s.elastic+(cfg.damping-2.)*(2.+approach),.2,.92);
                    } else if (b>0) {""")
    with TemporaryDirectory() as folder:
        path = Path(folder)/"field108.cpp"
        path.write_text(src)
        with patch.object(court,"CPP",path),patch.object(court,"FLAGS",(*court.FLAGS,"-I",str(Path(__file__).parent))):
            return COMPILE()


@contextmanager
def physics(drag,depth=0.):
    def world(params):
        copied = params.copy()
        copied[106] = drag
        copied[118] += depth
        return DEFAULT(copied)
    with patch.object(court,"runtime",runtime),patch.object(court,"Court",world):
        yield


def roster():
    for test in NAMES:
        normal = test in NAMES[:2]
        for i in range(24 if normal else 12):
            level = (.57,.63,.69)[i//2%3] if normal else .63
            drag = (0.,.115,.145)[(i+i//6)%3]
            law = ("constant","speed") if i%2==0 else ("disk","both")
            roles = law if normal else (test if test in ("linear","reverse") else "disk",)
            if test=="nominal":
                seed,render = 210802,i<8
            elif test=="adverse":
                seed,render = 210803,i<4
            else:
                seed,render = 210804,False
            for material in roles:
                yield dict(i=i,level=level,drag=drag,seed=seed,name=material,test=test,render=render)


def manifest():
    deps = sim.sources()|{Path(__file__),Path(reader.__file__),Path(reader.wait.__file__),PLAN}
    with LOCK.open("x") as f:
        json.dump(dict(pins=pin(deps),roster=list(roster())),f,indent=1,allow_nan=False)
        f.write("\n")


def settings(name,level):
    if name in ("linear","reverse"):
        return level,2.+(.11 if name=="linear" else -.11),0.
    return laws.law_at(name,level)


def target(spec):
    material,damping,recoil = settings(spec["name"],spec["level"])
    if damping>=1.5:
        return base_root(material,damping-2.)
    return 1000*sim.base.demand((material,damping,recoil))


def base_root(e,slope):
    v = reader.TARGET
    return 1000*sim.base.bisect(0.,v,lambda d:(v+d)*(1+e+slope*(2-v-d))>2*v)


def series(spec,kind):
    test = spec["test"]
    out = []
    for j in range(15):
        depth = {"toward":.235,"away":-.235}.get(test,0.) if j%3==2 else 0.
        with physics(spec["drag"],depth):
            samples,view = sim.drop(spec["seed"],spec["i"],j,settings(spec["name"],spec["level"]),
                                    stress=test=="adverse",hold=test=="hold",missing=test=="miss")
        if test=="shifted":
            samples[:,8] += np.clip(samples[:,0]-.105,0.,.13)*.10
        if test=="hold":
            assert not np.any(samples[:,court.CLOSING])
        h = court.contacts(samples)
        out.append(dict(record=sim.record(samples,view,kind),hit=h[0].tolist() if len(h) else None))
    return dict(spec=spec,kind=kind,target=target(spec),rows=out)


def run(kind):
    import cv2
    cv2.setNumThreads(1)
    design = json.loads(LOCK.read_bytes())
    assert pin(map(Path,design["pins"]))==design["pins"]
    t = process_time()
    groups = []
    for spec in design["roster"]:
        if kind=="mjpg" and not spec["render"]:
            continue
        groups.append(series(spec,kind))
        if len(groups)%6==0:
            print(kind,len(groups),round(process_time()-t,2),flush=True)
    sim.store(ROOT/(kind+".json.gz"),dict(pins=pin({LOCK}),groups=groups,cpu=process_time()-t))


if __name__=="__main__":
    for action in sys.argv[1:]:
        if action=="lock":
            manifest()
        elif action in ("proxy","mjpg"):
            run(action)
        else:
            raise ValueError(action)
