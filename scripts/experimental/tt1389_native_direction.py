"""Repeat both tied TT1388 corrections with live vision on every reserved case."""
from pathlib import Path
from time import process_time
import sys
from . import tt1387_native_block as N, tt1388_block_direction as A
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1389_native_direction')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(A.__file__),Path(N.__file__),A.PLAN,A.ROOT/'summary.json',
             N.PLAN,N.ROOT/'summary.json',N.M.D.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Check every TT1388 direction and constant adjustment on live camera '
        'inputs on the same 18 reserved cases as TT1387. Require live reissue '
        'for both. A tie cannot establish use of sideways optical speed. '
        'No new fitting, no fresh results, no follow-on rally claims.'))


def run(slot):
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    N.P.S.C.worker([int(slot)])
    a = N.P.S.M.WORLD[0][0]
    a.max_steps = 1000000
    m,arm = N.P.T.motor('prior'),N.M.R.rotary.Arm()
    model = _read(A.PLAN)['model']
    tests = [r for r in _read(A.D.ROOT/'summary.json')['rows'] if r['group']!='train']
    earlier = _read(N.ROOT/'summary.json')['rows']
    expected = _read(A.ROOT/'summary.json')['rows'][7:]
    rows = []
    for i,(r,t,b) in enumerate(zip(tests,expected,earlier,strict=True)):
        f = ROOT/f'case-{i:02}.json.gz'
        assert r['launch']==t['launch']==b['launch'] and r['k']==t['k']
        if not f.exists():
            start = process_time()
            result = N.trial(a,m,arm,r,A.policies(model,r['onset'])[1:3])
            _write(f,dict(protocol=_hash(PLAN),i=i,cpu=process_time()-start,**result))
        v = _read(f)
        assert v['protocol']==_hash(PLAN) and i==v['i']
        assert v['base']==_read(N.ROOT/f'case-{i:02}.json.gz')['base']
        y = [branch['replay']['legal'] for branch in v['branches']]
        rows.append(dict(digest=_hash(f),group=r['group'],launch=r['launch'],prior=r['paid'],
                         block=b['live'][1],offline=t['paid'][1:3],live=y))
        print(i,r['launch'],r['paid'],t['paid'][1:3],y,round(v['cpu'],2),flush=True)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
