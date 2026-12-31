"""Record later agreement on the two optical lows and audit the fitted hypotheses."""
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import desk_fit48 as fit
from .desk_fit48 import ROOT


def check_motion(x, arrival, k):
    frame, q = fit.observations()[k]
    setup = fit.parameters(x[None], *arrival)
    a, b = frame.lows()
    clock = .001*(frame.stamp_ms[[a,b]]-x[0])
    n = min(len(q), int(np.ceil((clock.max()+.120)*30)))
    observed = fit.mirror.Replay(setup).play(q[None,:n])
    read = fit.mirror.Stream(setup)
    parts = np.concatenate([read.accept((i+1)/30., v) for i,v in enumerate(q[:n])],axis=1)
    np.testing.assert_allclose(parts,observed,rtol=0.,atol=1.e-8)
    np.testing.assert_allclose(parts[0,:,-1,2:5],q[:n],rtol=0.,atol=1.e-11)


def summary(r):
    valid = r[:,2]==1.
    return dict(reconstructions=len(r), cost=float(r[:,0].mean()), matches=int(r[:,1].sum()),
                complete=int(valid.sum()), horizontal=float(r[:,3].mean()), vertical=float(r[:,4].mean()),
                first_ms=float(r[:,5].mean()), second_ms=float(r[:,6].mean()),
                drift=float(np.median(r[valid,11])) if valid.any() else None)


def main():
    t = process_time()
    source = ROOT/"selection.json"
    d = json.loads(source.read_bytes())
    assert fit.pins(d["pins"])==d["pins"]
    with np.load(ROOT/"fit.npz") as data:
        x,a,y = [data[k] for k in ("candidates","measurements","incoming")]
    assert fit.shortlist(x,a[:,:4])==(d["best"],d["chosen"])
    np.testing.assert_array_equal(x,fit.candidates())
    rows = {}
    selected = [0,1,2,*d["chosen"]]
    actual = []
    for j,(k,(f,q)) in enumerate(fit.observations().items()):
        i = f.lows()
        actual.append(dict(key=k, drift=float(f.xy[i[1],0]-f.xy[i[0],0]),
                    interval=float(np.diff(f.stamp_ms[i])[0]), last=float(f.read_ms[f.approach()[-1]])))
        incoming = {tuple(r[:2]):fit.source.incoming(f,*r[:2]) for r in x[selected]}
        check = fit.score(x[selected],f,q,incoming)
        np.testing.assert_allclose(check,a[selected,j],rtol=0.,atol=1.e-11)
        for m in selected:
            check_motion(x[m],y[m,j],k)
    for m in selected:
        rows[m] = dict(config=dict(zip(fit.FIELDS,x[m].tolist(),strict=True)),
                       first=summary(a[m,:4]), later=summary(a[m,4:]), all=summary(a[m]),
                       individual=[dict(zip(fit.OBS,v,strict=True)) for v in a[m].tolist()])
    test, prior = rows[d["best"]]["later"], rows[0]["later"]
    print(d["best"],test,prior)
    accepted = test["cost"]<prior["cost"] and test["matches"]>=3
    files = [source,*d["pins"],Path(__file__)]
    with (ROOT/"summary.json").open("x") as f:
        json.dump(dict(best=d["best"], shortlisted=d["chosen"], candidates=len(x),
            recorded=actual, rows=rows, passes=accepted, cpu=d["cpu"]+process_time()-t,
            public=d["public"], pins=fit.pins(files)), f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
