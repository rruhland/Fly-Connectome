"""CL2088. Reconstruct earlier observation cuts for short-look movement."""
from pathlib import Path
import sys
import numpy as np

from . import rally_serve88_prior as prior, rally_serve88_archive as source
from .rally_serve88_archive import ROOT, history


def when(p,cue,start):
    t = next((k for k,o in enumerate(p["obs"][:cue]) if prior.rising(o[1])), cue)
    return min(t,start["index"][1])


def capture(panels):
    from . import rival_clearance as witness
    from scripts.experimental import tt1432_long_cut as long
    files = {ROOT/"PRIOR.md", Path(__file__),Path(prior.__file__)}
    ready = source.read(panels[0],0,files)["ready"]
    with witness.court(ready,files) as (w,a,cad,counters):
        m = long.P.T.motor("prior")
        for panel in panels:
            saved = []
            paths = set(files)
            for (_,i),p,r,cue,start,end in source.cases((panel,),paths):
                at = when(p,cue,start)
                if at == start["index"][1]:
                    continue
                assert not np.any(p["actions"][:at])
                a.launch(p["shot"], card=p["card"])
                a.partner.reset(seed=p["card"]["seed"])
                last = None
                for t in range(at+1):
                    q = a.joints.copy()
                    np.testing.assert_array_equal(q[:5],p["obs"][t][2])
                    if t == at:
                        ref = a.data.ctrl[a._arm_ids[1][2]].copy()
                        np.testing.assert_allclose(ref[:5],p["obs"][t][3],atol=1.e-10,rtol=0.)
                        args = (np.zeros_like(m.actor.gain), q, last, ref, m.limits[0])
                        cut = long.P.cache._Cut.capture(a, args)
                        saved.append(dict(index=[i,t], state=cut.state, received=cut.received,
                                          q=q,prev=last,ref=ref,latch=long.P.V.table_contact(p["events"], t)))
                        break
                    last = q
                    _,_,end,cap,_ = a.exchange(np.array(p["actions"][t]),w.W.motor.MP.FAR_COMMAND)
                    assert not end and not cap
                assert w.digest_json(a.events) == w.digest_json([e for e in p["events"] if e["step"]<=at])
            path = ROOT/f"rise-{panel}.npz"
            with path.open("xb") as out:
                np.savez_compressed(out, **({k:np.stack([r[k] for r in saved]) for k in saved[0]}
                                             if saved else {}))
            source.save(path.with_suffix(".json"), paths|{path}, panel=panel, records=len(saved))
            print(panel,len(saved),history.cpu(),flush=True)


def cases(panels,files):
    for panel in panels:
        path = ROOT/f"rise-{panel}.npz"
        assert source.checked(path.with_suffix(".json"), files)["panel"] == panel
        with np.load(path) as data:
            contexts = [dict(zip(data.files, values, strict=True)) for values in
                        zip(*(data[k] for k in data.files), strict=True)]
        for index,p,r,cue,start,end in source.cases((panel,),files):
            at = when(p,cue,start)
            if at != start["index"][1]:
                start = contexts.pop(0)
                assert list(start["index"]) == [index[1],at]
            yield index,p,r,cue,start,end
        assert not contexts


if __name__ == "__main__":
    sys.setrecursionlimit(8500)
    capture(tuple(source.PANELS))
