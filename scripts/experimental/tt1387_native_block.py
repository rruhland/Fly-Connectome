"""Check the practiced low block and static geometry with live native vision."""
from contextlib import nullcontext
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np
from . import tt1386_low_block as M, tt1246_joint_transfer as N
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1387_native_block')
PLAN = ROOT/'protocol.json'
P,L,R = M.P,M.D.L,M.P.R


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (M,M.D,N,R,R.O)]
    files += [Path(__file__),M.PLAN,M.ROOT/'summary.json',M.D.PLAN,M.D.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Replay every reserved TT1386 case with live vision and native feedback. '
        'Reissue the archived commands and test static and practiced low blocks from '
        'the same onset. Compare to offline screen. Include prior successes. Record '
        'all event and command checksums and contact locations. The TT1386 promotion '
        'gate already failed. This checks whether any gains survive live optics.'))


def trial(a,m,arm,r,params):
    pt = _read(Path(r['f']))['points'][r['j']]
    k = r['k']
    w = pt['windows'][k]
    partner = L.audit.pilot.S if r['panel']==1301 else (
        P.F.N.S if r['panel']==1255 else P.PANELS[r['panel']].S)
    d = pt['placements']['delivered'][k]
    case = dict(leg=k,arrival=R.O.A.receipts.arrival(pt['events'],d))
    with (P.T.course(a),partner.enabled(a),P.S.C.NEAR.local.partner.enabled([]),
          P.F.guard.enabled(a) if r['panel']==1255 else nullcontext()):
        state = R.setup(a,pt,w,0)
        assert state[-1]==w['pre']
        base = R.O.branch(case,state[0],np.asarray(pt['actions'][w['t']:w['t']+170]))
        assert base['legal']==r['paid']
        out = []
        for p in params:
            class Select:
                def __init__(self,m,mem):
                    self.block = M.Block(arm.coef,p)

                def step(self,j,x,q,prev,ref,limits):
                    if not j:
                        assert M.D.left(x)
                    if j>=20:
                        return np.zeros(6)
                    return np.r_[self.block.step(j,x,ref[None],limits)[0],0.]
            with patch.object(P.T,'Select',Select):
                b = N.trial(a,m,state,pt,case,None,np.zeros(6),1)
            assert b['replay']['commands']==R.digest_json(b['tape'])
            b['hit'] = a.point_placements()['delivered'][k]['near_contact']
            out.append(b)
    return dict(base=base,branches=out)


def run(slot):
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    a.max_steps = 1000000
    m,arm = P.T.motor('prior'),M.R.rotary.Arm()
    s = _read(M.ROOT/'summary.json')
    params = [M.STATIC,s['stats']['selected']]
    tests = [r for r in _read(M.D.ROOT/'summary.json')['rows'] if r['group']!='train']
    rows = []
    for i,(r,t) in enumerate(zip(tests,s['other'],strict=True)):
        f = ROOT/f'case-{i:02}.json.gz'
        assert (r['launch'],r['k'])==(t['launch'],t['k'])
        if not f.exists():
            start = process_time()
            result = trial(a,m,arm,r,params)
            _write(f,dict(protocol=_hash(PLAN),i=i,cpu=process_time()-start,**result))
        v = _read(f)
        assert v['protocol']==_hash(PLAN) and i==v['i']
        y = [b['replay']['legal'] for b in v['branches']]
        rows.append(dict(digest=_hash(f),group=r['group'],launch=r['launch'],prior=r['paid'],
                         offline=t['paid'],live=y))
        print(i,r['launch'],r['paid'],t['paid'],y,round(v['cpu'],2),flush=True)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
