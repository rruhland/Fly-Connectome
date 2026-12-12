"""Use lateral optical speed to compensate for sideways launch after low blocks."""
from pathlib import Path
import sys
import numpy as np
from . import tt1386_low_block as M
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1388_block_direction')
PLAN = ROOT/'protocol.json'
P,D = M.P,M.D
ROLES = ['block','direction','fixed','reversed','prior']


def fit():
    """Teacher uses only TT1386 practice, with native outcomes for labels."""
    s = _read(M.ROOT/'summary.json')
    params = np.array(_read(M.PLAN)['candidates'])
    p = np.column_stack([np.ones(len(params)),params])
    z = []
    for r,t in zip(_read(D.ROOT/'summary.json')['rows'],s['training']):
        assert r['group']=='train' and r['launch']==t['launch']
        # Exclude poorly supported fits. Use positive and negative outcomes together.
        mask = np.array(t['inside'])
        if mask.sum()<10:
            continue
        w = np.linalg.lstsq(p[mask],np.array(t['exit'])[mask,0],rcond=None)[0]
        z.append([r['launch'],r['onset'][3],p[s['stats']['idx']]@w,w[3]])
    _,x,y,g = np.array(z).T
    a,b = np.polyfit(x,y,1)
    return dict(rows=z,base=s['stats']['selected'],slope=a,offset=b,mean=y.mean(),
                gain=float(np.median(g)),target=.3)


def policies(model,onset):
    y = model['slope']*onset[3]+model['offset']
    target = model['target']
    dr = np.array([0.,target-y,target-model['mean'],y-target])/model['gain']
    params = np.tile(model['base'],(4,1))
    params[:,2] += np.clip(dr,-.12,.12)
    return params


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(M.__file__),Path(D.__file__),M.PLAN,M.ROOT/'summary.json',
             D.PLAN,D.DATA,D.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='After reviewing TT1386 faults, test whether opposite optical '
        'horizontal speeds require different low block roll. Fit the effect of '
        'roll on centered outgoing speed within each practice shot. Estimate '
        'lateral arrival to exit coupling across shots. Correct at onset to '
        'target 0.3 m/s toward mid-table. Compare no correction, average '
        'correction, reverse and prior. No candidate search at deployment. '
        'All reused cases are development. Stop after this single direction test '
        'if it does not improve shot counts on other launches.',
        gate='Require at least two more awards across the other 18 than the '
        'practiced block, more than both controls, no decline on first three '
        'reserved, at most one loss vs prior across the 15 transfer. Confirm '
        'in live reissue before considering any further use.',model=fit(),roles=ROLES))


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    sim = P.cache._env(a).engine.predict
    m,arm = P.T.motor('prior'),M.R.rotary.Arm()
    rows = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for r,c in D.load(m):
            args = policies(p['model'],r['onset'])
            rows.append(M.assess(a,sim,m,arm,r,c,args))
    stats = {}
    for group in ('train','held','transfer'):
        cases = [r for r in rows if r['group']==group]
        stats[group] = M.stats(cases)
    first = np.array(stats['held']['legal'])
    total = first+stats['transfer']['legal']
    ok = (total[1]>=total[0]+2 and total[1]>max(total[2:]) and first[1]>=first[0]
          and stats['transfer']['lost'][1]<=1)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=stats,passed=bool(ok)))
    print(stats,bool(ok))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
