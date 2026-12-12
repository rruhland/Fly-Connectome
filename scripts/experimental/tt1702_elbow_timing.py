"""Test advancing the reversal on fast wings in recorded incumbent commands."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt1700_paired_effects as T
from .tt4_transfer_trial import _hash,_read,_write
D,P = T.D,T.P
ROOT = Path('artifacts/tt1702_elbow_timing')
PLAN = ROOT/'protocol.json'
NAMES = ['prior','advance','reverse','double','elbow','both','opposite','late']


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(T.__file__),T.PLAN,T.ROOT/'summary.json',Path(D.B.__file__)]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        names=NAMES,method='Observed earlier elbow reversal on legal fast wings in prior '
        'rapid panels including 1605 and 1652. Test paired five-tick elbow advance using '
        'mean matched command contrast, its negative and double, simple elbow release, '
        'with shoulder, reversed and delayed. Use projected nominal arrival from first '
        'optical packet, predicted last tick = round(60*d+1). Only apply from +6. '
        'Reissue existing signed increments with fixed subsequent feedback tape. '
        'Compare isolated historical legal awards at the same incoming states. '
        'Not a policy or live counterfactual. TT1430, 1502, 1507 as earlier and '
        '1543, 1605, 1652 as later. Both previously inspected for associations.',
        gate='Advance should add at least two net legal in aggregate, nonnegative '
        'on both panels, beat reverse and lose at most two. For other edits test '
        'only a direction improved in both panels before continuing.'))


def clock(x):
    return round(60*(-1.53-x[1])/x[4]+1.)


def pulses(x):
    j = np.arange(6,38)-clock(x)
    edit = np.zeros((len(NAMES),32,5))
    for dt,v in enumerate([.10,.18,.15,-.23,-.13],-5):
        edit[1,j==dt,2] = v
        edit[7,j==dt+2,2] = v
    edit[2] = -edit[1]
    edit[3] = 2*edit[1]
    edit[4,(j>=-5)&(j<=-3),2] = .16
    edit[4,j==-2,2] = .08
    edit[5] = edit[4]
    edit[5,(j>=-6)&(j<=-2),1] = .08
    edit[6] = -edit[5]
    return edit


def stats(rows):
    y = np.array([r['legal'] for r in rows])
    return dict(n=len(rows),legal=y.sum(0).tolist(),saved=(y&~y[:,:1]).sum(0).tolist(),
        lost=(~y&y[:,:1]).sum(0).tolist(),union=int((y.any(1)&~y[:,0]).sum()),
        matches=sum(r['observed'] is not None and abs(r['clock']-r['observed'])<=1 for r in rows),
        touches=sum(r['observed'] is not None for r in rows))


def report(rows):
    h = {k:stats([r for r in rows if k=='all' or r['part']==k]) for k in ('earlier','later','all')}
    y = h['all']['legal']
    passed = (y[1]>=y[0]+2 and y[1]>y[2] and h['all']['lost'][1]<=2 and
              all(s['legal'][1]>=s['legal'][0] for s in h.values()))
    return dict(stats=h,passed=passed)


def run(slot):
    for p in (_read(PLAN),_read(T.PLAN)):
        assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    start = process_time()
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    rows = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for i,(r,pt,w,c,latch) in enumerate(T.items(m)):
            x = w['ticks'][0]['x']
            if D.B.family(x)=='other':
                continue
            tape = D.tape(pt,w['t']+6)
            u = np.clip(tape+pulses(x),-.8,.8)
            np.testing.assert_array_equal(u[0],tape)
            z = D.score(a,sim,c,latch,u)
            assert r['paid']==z['legal'][0]
            k = next(j for j,z0 in enumerate(pt['windows']) if z0['t']==w['t'])
            contact = pt['placements']['delivered'][k]['near_contact']
            obs = None if contact is None else contact['step']-w['t']-1
            rows.append(dict(prefix=r['prefix'],launch=r['launch'],leg=k,side=D.B.family(x),
                part='earlier' if i<122 else 'later',panel=r['panel'],clock=clock(x),observed=obs,
                legal=z['legal'].tolist(),exit=z['exit'][:,2:5].tolist()))
    s = report(rows)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,cpu=process_time()-start,**s))
    print(s)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
