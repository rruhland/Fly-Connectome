"""Test the unchanged TT1772 policy with refreshed servo and motor feedback."""
from pathlib import Path
from time import process_time
import numpy as np
from . import tt1772_momentum_transfer as V, tt1741_servo_practice as F
from .tt4_transfer_trial import _read,_write,_hash

M,P,R = V.M,V.P,F.R
ROOT = Path('artifacts/tt1773_momentum_refresh')
PLAN = ROOT/'protocol.json'


def run():
    ROOT.mkdir()
    files = [Path(m.__file__) for m in (V,M,F,R)]
    files += [Path(__file__),M.BANK,V.PLAN,V.ROOT/'summary.json',F.PLAN,F.DATA,F.ROOT/'summary.json']
    for plan in (V.PLAN,F.PLAN):
        assert all(_hash(Path(f))==h for f,h in _read(plan)['pins'].items())
    assert _read(R.ROOT/'summary.json')['passed']
    _write(PLAN,dict(pins={str(f):_hash(f) for f in files},
        roles=V.ROLES[:3],method='Score the same frozen direct learner from TT1772 on the '
        'same 39 historical fast wings. Refresh encoder feedback and +10 readout '
        'with TT1740. Require original and release agreement with TT1741. No re-fit, '
        'future optical packets held fixed, no live evaluation.'))
    original = _read(V.ROOT/'summary.json')['rows']
    with np.load(F.DATA) as data:
        expected = data['legal'][46:][:,[0,4]]
    start = process_time()
    P.S.C.worker([1])
    a = P.S.M.WORLD[0][0]
    m,sim,model = P.T.motor('prior'),P.cache._env(a).engine.predict,M.Policy.load()
    rows = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for i,item in enumerate(F.items(m)):
            if i<122:
                continue
            r,pt,w,c,latch = item
            ticks = w['ticks'][:7]
            if M.cue(ticks) is None:
                continue
            saved = original[len(rows)]
            assert saved['prefix']==r['prefix']
            dz = V.adjustments([model],ticks)[:3]
            np.testing.assert_array_equal(dz[2],saved['adjustment'])
            z,h,first = R.measure(a,sim,m,item,dz)
            np.testing.assert_array_equal(z['legal'][:2],expected[len(rows)])
            rows.append(dict(panel=r['panel'],prefix=r['prefix'],launch=r['launch'],
                legal=z['legal'].tolist(),servo=first['legal'].tolist(),exit=z['exit'][:,2:5].tolist()))
    assert len(rows)==39
    total = V.stats(rows)
    print(total,flush=True)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),total=total,rows=rows,cpu=process_time()-start))


if __name__=='__main__':
    run()
