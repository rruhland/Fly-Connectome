"""Look up TT1502 openings against TT905 and TT994 separately at TT1402 scales."""
from pathlib import Path
import numpy as np
from . import tt1535_opening_probe as M, tt1402_prior_memory as Q
from .tt4_transfer_trial import _hash, _read, _write


def run():
    p = _read(Q.PLAN)
    assert all(_hash(Path(f))==p['pins'][f] for f in p['training'])
    s = _read(M.ROOT/'summary.json')
    ids, x, y = map(np.array,zip(*list(Q.training(p))[:-7]))
    assert len(x)==3170 and y[:2978].sum()==2930 and y[2978:].sum()==168
    rows = []
    for i,h in enumerate(s['files']):
        f = M.ROOT/f'case-{i:02}.json'
        assert _hash(f)==h
        r = _read(f)['row']
        pt = M.opening(_read(M.L.ROOT/f'prior-{i:02}.json.gz'))
        key = Q.key(pt['windows'][0])
        assert r['onset']==key[:6] and r['actual'] not in ids
        d = np.linalg.norm((x-key)/p['scale'],axis=1)
        def neighbors(start,stop):
            near = np.argsort(d[start:stop],kind='stable')[:5]+start
            return dict(wins=int(y[near].sum()),distance=d[near].tolist(),ids=ids[near].tolist())
        rows.append(dict(i=i,tt905=neighbors(0,2978),tt994=neighbors(2978,len(ids))))
    _write(M.ROOT/'neighbors.json',dict(summary=_hash(M.ROOT/'summary.json'),
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f)
              for f in (Path(__file__),Path(Q.__file__),Q.PLAN)},rows=rows))
    print([[r['i'],*[r[k]['wins'] for k in ('tt905','tt994')]] for r in rows])


if __name__=='__main__':
    run()
