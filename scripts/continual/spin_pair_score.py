"""CL1491. Validate unchanged observations and match visits under opposite initial spins."""
from pathlib import Path
import sys
import gzip
import json
import numpy as np
from unittest.mock import patch
from . import spin_pair as trial,pitch_bridge_score as score
from .spin_pair import original,ROOT,MODES
from .impact_frame import digest


def inspect(a,b):
    assert all(a[k]==b[k] for k in ('seed','angle','level','sign','offer','release_z'))
    v,w = trial.LAUNCH(a['seed'])
    other,reversed_w = trial.launch(b['seed'])
    assert v==other and w[0]!=0 and np.array_equal(w*[-1,1,1],reversed_w)
    left,right = a['contacts'][0],b['contacts'][0]
    t = min(left['time'],right['time'])
    pre = [(x,y) for x,y in zip(a['trace'],b['trace'],strict=True) if x['obs']['now']<t]
    same = {k:all(x[k]==y[k] for x,y in pre) for k in ('obs','encoder','issued')}
    first = {k:next((x['i'] for x,y in zip(a['trace'],b['trace'],strict=True)
                     if x[k]!=y[k]),None) for k in same}
    if a['offer']==0:
        assert a['x']==b['x'] and a['cue']==b['cue']
    return dict(seed=a['seed'],spin=w.tolist(),time=t,identical=same,pre=len(pre),different=first,
                outgoing=[c['outgoing'][1] for c in (left,right)],
                count=[score.audit.powered(r['contacts']) for r in (a,b)])


def contrast():
    files = {Path(__file__),Path(trial.__file__),Path(original.__file__),
             Path(score.__file__),Path(trial.base.original.__file__),ROOT/'PROTOCOL.md'}
    for d in (ROOT,original.ROOT):
        p = d/'results.json'
        files.add(p)
        assert all(digest(k)==v for k,v in json.loads(p.read_text())['pins'].items())
    results = {}
    for mode in MODES:
        cases = []
        for g in range(4):
            sources = [ds.path(g,mode) for ds in (original,trial)]
            files.update(sources)
            a,b = [json.loads(gzip.decompress(s.read_bytes())) for s in sources]
            cases.extend(inspect(x,y) for x,y in zip(a,b,strict=True))
        h = np.array([v['count'] for v in cases])
        vel = np.array([v['outgoing'] for v in cases])
        info = dict(n=len(cases),same_first=sum(all(r['identical'].values()) for r in cases[::2]),
                    totals=h.sum(axis=0).tolist(),worst=int(h.min(axis=1).sum()),
                    mean_absolute_shaft=abs(vel).mean(axis=0).tolist(),
                    mean_change=float(abs(vel[:,0]-vel[:,1]).mean()))
        print(mode,info,h.tolist())
        results[mode] = dict(info=info,cases=cases)
    doc = dict(results=results,pins={str(p):digest(p) for p in sorted(files)},cpu=trial.cpu())
    with (ROOT/'comparison.json').open('x') as f:
        json.dump(doc,f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='score':
        with patch.object(score,'corrected',trial):
            score.main(trial)
    else:
        contrast()
