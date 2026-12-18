"""CL461. Trace a public change to the first emitted pulse."""
from pathlib import Path
import json
import numpy as np
from . import six_seconds as trial,transfer_audit as audit

ROOT = Path('artifacts/cl461_bus_memory')


def trace(row):
    buses = [trial.interface.Limited(trial.snapshot.restore(slow=True,frozen=flag),False)
             for flag in (False,True)]
    unit = trial.interface.pulses.PERIOD
    r = row['record']
    before = buses[0].player.model.n
    internal,positions,rounded = [],[],[]
    peak = 0.
    first = None
    for i,((x,q,*_),expected) in enumerate(zip(r['history'],r['tape']['actions'],strict=True)):
        pos = None if x is None else np.asarray(x)
        u = buses[0].step(pos,np.asarray(q))
        np.testing.assert_array_equal(np.r_[u,0.],expected)
        if first is not None:
            continue
        v = buses[1].step(pos,np.asarray(q))
        a,b = (p.player for p in buses)
        if not np.array_equal(a.model.recent[-1][3],b.model.recent[-1][3]):
            internal.append(i)
        if i%2==0:
            if not np.array_equal(a.ref,b.ref):
                positions.append(i)
            if not np.array_equal(np.rint(a.ref/unit),np.rint(b.ref/unit)):
                rounded.append(i)
            peak = max(peak,float(np.max(np.abs(a.ref-b.ref))/unit))
        if not np.array_equal(u,v):
            first = i
    assert buses[1].player.model.n==before
    return dict(actions=internal,refs=positions,rounded=rounded,max_counts=peak,sent=first,
                ticks=len(r['history']),prior=before,new=buses[0].player.model.n-before)


def report():
    files = [Path(__file__),Path(trial.__file__),Path(audit.__file__)]
    rows = []
    for i in range(2):
        path = trial.ROOT/f'online-{i}.json.gz'
        files.append(path)
        result = trace(audit.load(path)[0])
        rows.append(result)
        print(i,[(k,(len(v),v[:1]) if isinstance(v,list) else v) for k,v in result.items()])
    pins = {str(f.resolve().relative_to(Path.cwd())):trial.snapshot.digest(f) for f in files}
    (ROOT/'results.json').write_text(json.dumps(dict(rows=rows,pins=pins),indent=2)+'\n')


if __name__=='__main__':
    report()
