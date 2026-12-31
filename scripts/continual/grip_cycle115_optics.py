"""Retrospective loaded-mode comparison on public CL2048 records."""
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import blade_clock84_replay as prior, grip_cycle115_score as score
from .grip_cycle115 import blade,delivery,ROOT

PLAN=ROOT/"OPTICS.md"
OUT=ROOT/"optics.json"
ORIGINAL=prior.ROOT/"optical.json"
NAMES={"rigid":"rigid","desk_shift":"unloaded","desk_pitch":"000","mild":"001","strong":"111"}
MODES="""
namespace loaded115 {
using namespace blade84;
constexpr Spec high{desk_pitch.omega,desk_pitch.decay,strong.share,
                    desk_pitch.lever,true,true};
constexpr Spec choices[]={rigid,desk_pitch,desk_pitch,high,strong,blade_only};
}
"""


def compile_optics(src):
    # Reuse the same mirror and native replay. Replace solely the response
    # lookup, and use the shared angular kick for slots 2,3,4.
    kick=score.KICK.replace("motor.kind","kind").replace("motor.blade.","tool->")
    src=prior.once(src,"ordinal++; hit_time=now;",kick+"ordinal++; hit_time=now;")
    src=prior.once(src,'#include "blade_clock84.hpp"\n// CL2014.',
                   '#include "blade_clock84.hpp"\n'+MODES+'\n// CL2014.')
    assert src.count("blade84::models[kind]")==3
    return blade.compile_source(src.replace("blade84::models[kind]","loaded115::choices[kind]"))


def summary(data,xs,chosen):
    best=int(data[:,:4,0].mean(1).argmin())
    def report(n):
        z=data[n]
        def part(a):
            return dict(cost=float(a[:,0].mean()),joint=int(a[:,1].sum()),
                        low_ms=float(a[:,-1].mean()))
        return dict(early=part(z[:4]),later=part(z[4:]),individual=z.tolist())
    return dict(selected=best,settings=xs[best].tolist(),best=report(best),
                fixed={j:report(j) for j in chosen})


def main():
    t=process_time()
    selection=prior.sources()
    data=json.loads(ORIGINAL.read_bytes())["models"]
    files={Path(__file__),Path(score.__file__),PLAN,ORIGINAL,prior.INDEX,
        Path(prior.__file__),prior.MIRROR,prior.CPP,prior.CPP.with_suffix(".hpp"),
        *map(Path,selection["pins"])}
    with np.load(prior.grid.ROOT/"fit.npz") as f:
        xs,incoming=f["candidates"],f["incoming"]
    obs=prior.grid.observations()
    assert list(obs)==list(range(51,59))
    records={}
    prior.library.cache_clear()
    with patch.object(prior,"compile_source",compile_optics):
        for name,key in NAMES.items():
            a=prior.assess(name,xs,incoming,list(obs.values()))
            rec=summary(a,xs,selection["chosen"])
            if key in ("rigid","unloaded"):
                old=data["rigid" if key=="rigid" else "desk_pitch"]
                assert rec["selected"]==old["chosen"]
                np.testing.assert_array_equal(rec["best"]["individual"],old["per_record"])
            records[key]=rec
            print(key,rec["selected"],rec["best"]["later"],round(process_time()-t,2),flush=True)
    prior.library.cache_clear()
    with OUT.open("x") as f:
        json.dump(dict(models=records,pins=delivery.pins(files),cpu=process_time()-t),
                  f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
