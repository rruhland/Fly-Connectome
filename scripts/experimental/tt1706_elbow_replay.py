"""Check agreement of the isolated tape assay with the first live interventions."""
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager
import sys
import numpy as np
from . import tt1704_elbow_audit as A
from .tt4_transfer_trial import _read,_write,_hash
L,T = A.L,A.T
D,P = T.D,T.P
ROOT = Path('artifacts/tt1706_elbow_replay')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'physical.npz'


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(T.__file__),Path(D.__file__),Path(L.__file__),L.PLAN,
             L.ROOT/'prior.json',T.PLAN,T.ROOT/'summary.json']
    groups = []
    for i,h in enumerate(_read(L.ROOT/'prior.json')['files']):
        f = L.ROOT/f'prior-{i:02}.json.gz'
        assert _hash(f)==h
        files.append(f)
        for j,pt in enumerate(D.read(f)['points']):
            rows = [r for r in D.B.point_rows(pt,i,'tt1703') if r['leg']]
            if rows:
                groups.append(dict(panel='tt1366',f=str(f),j=j,rows=rows))
    assert sum(len(g['rows']) for g in groups)==_read(L.ROOT/'prior.json')['coverage']['answered']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        offsets=[0,6],groups=groups,method='After TT1703 play, independently score '
        'TT1702 signed command changes in isolation for all original fast wings. '
        'Compare fixed command tape versus actual live feedback on matched '
        'prefixes. Diagnostic only. Store earlier cuts for later training.'))


@contextmanager
def study():
    with patch.multiple(D,ROOT=ROOT,PLAN=PLAN,DATA=DATA,OFFSETS=[0,6]):
        yield


def capture(slot):
    with study():
        D.run(slot)


def load(m,offset):
    with study():
        yield from D.load(m,offset)


def compare(rows,edits):
    out = []
    for e in edits:
        if not e['matched']:
            continue
        r, = [v for v in rows if (v['launch'],v['leg'])==(e['launch'],e['leg'])]
        assert e['paid'][0]==r['legal'][0]
        out.append(dict(launch=r['launch'],leg=r['leg'],prior=e['paid'][0],live=e['paid'][1],
                        tape=r['legal'][4]))
    return out


def grade(slot):
    assert not _read(ROOT/'summary.json')['errors']
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    rows = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for r,pt,w,c,latch in load(m,6):
            x = w['ticks'][0]['x']
            if D.B.family(x)=='other':
                continue
            u = np.clip(D.tape(pt,w['t']+6)+T.pulses(x),-.8,.8)
            z = D.score(a,sim,c,latch,u)
            assert r['paid']==z['legal'][0]
            h = pt['placements']['delivered'][r['leg']]['near_contact']
            rows.append(dict(prefix=r['prefix'],launch=r['launch'],leg=r['leg'],clock=T.clock(x),
                observed=None if h is None else h['step']-w['t']-1,legal=z['legal'].tolist()))
    audit = A.ROOT/'summary.json'
    paired = compare(rows,_read(audit)['changes'])
    s = T.stats(rows)
    _write(ROOT/'options.json',dict(stats=s,rows=rows,matched=paired,
                                     audit=_hash(audit),source=_hash(ROOT/'summary.json')))
    print(s,paired)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
