"""Recheck every public bounce action and measure first rises regardless of award."""
from pathlib import Path
from statistics import mean
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
from . import tt2200_carry_components as C
from .tt4_transfer_trial import _hash,_read,_write

E,H = C.E,C.H
ROOT = Path('artifacts/tt2201_component_audit')
RISES = ROOT/'rises.json'


def run(slot):
    ROOT.mkdir(exist_ok=True)
    files = [Path(__file__),C.PLAN,Path(C.__file__),Path(H.__file__)]
    rows = []
    with (E.J.G.longer_neck(),patch.object(E.B.board,'drawing',E.H.B.drawing),
          E.B.env(int(slot)) as (venue,hw),E.B.board.builder(E.B.SPEC),
          patch.object(E.D,'PROFILES',C.PROFILES)):
        for seed,k in C.JOBS:
            w = E.D.make_world(k,view='wrist')
            try:
                E.A.X.U.configure(w,venue)
                for role in C.ROLES:
                    path = C.ROOT/f'{k}-{role}.json.gz'
                    files.append(path)
                    t = _read(path)['trial']
                    assert t['seed']==seed
                    rows.append(dict(key=k,role=role,**H.replay(w,t)))
            finally:
                w.close()
    _write(RISES,dict(pins={str(f):_hash(f) for f in files},rows=rows))


def report():
    with C.study(C.ROLES):
        s = C.A.report()
    data = _read(RISES)
    assert all(_hash(Path(f))==v for f,v in data['pins'].items())
    s['pins'][str(RISES)] = _hash(RISES)
    del s['benefit']
    runs = s['runs']
    for role,d in runs.items():
        rises = [r for r in data['rows'] if r['role']==role]
        prev = None
        for r,h in zip(d['rows'],rises,strict=True):
            k = r['key']
            f = _read(C.ROOT/f'{k}-{role}.json.gz')
            assert h['key']==k and h['awarded']==bool(r['count'])
            if h['awarded']:
                assert abs(r['first']-h['rise_mm'])<1.e-7
            r.update(rise=h['rise_mm'],all_awards=f['trial']['score'])
            start = _read(C.ROOT/f'{k}-reset.json.gz')
            expected = dict(start['before']['bounce'])
            if role=='assumed':
                expected['e'] = .8
            elif prev is not None:
                if role=='carry':
                    expected = prev
                if role=='response':
                    expected['e'] = prev['e']
                if role=='gravity':
                    expected['g'] = prev['g']
            elif role!='assumed':
                assert f['trial']==start['trial'] and f['rgb']==start['rgb']
            assert f['before']['bounce']==expected
            prev = f['after']['bounce']
            r.update(initial=expected,final=prev)
        d['capped'] = sum(r['reason'] is None for r in d['rows'])
        d['physical_mae'] = mean(abs(r['rise']-120.) for r in d['rows'])
    def gain(a,b):
        x,y = runs[a],runs[b]
        return x['ten']>y['ten'] and x['capped']>=y['capped'] and x['physical_mae']<y['physical_mae']
    s['benefit'] = {r:gain(r,'reset') for r in ('carry','response','gravity')}
    s['benefit']['table'] = gain('reset','assumed')
    s['passed'] = s['retained'] and runs['carry']['ten']>=3
    return s


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(sys.argv[2])
    s = report()
    _write(ROOT/'summary.json',s)
    for k,r in s['runs'].items():
        print(k,[v['count'] for v in r['rows']],r['capped'],r['physical_mae'])
    print(s['benefit'],s['passed'])
