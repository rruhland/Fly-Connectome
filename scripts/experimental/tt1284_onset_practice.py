"""Matched intervention budget starting at ordinary onset, before six feedback actions."""
from contextlib import nullcontext
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import tt1283_fast_repairs as L
from .tt4_transfer_trial import _hash,_read,_write

P = L.P
ROOT = Path('artifacts/tt1284_onset_practice')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'referee.npz'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(L.__file__),L.PLAN,L.ROOT/'summary.json',P.PLAN,P.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Same 20 historical failures and budgets as TT1283. Change '
        'takeover to ordinary movement onset. Use the full optical drive '
        'estimated at that instant, then TT951 whole-stroke training. '
        'Only body feedback thereafter. Same perturbation seeds and doses '
        'relative to the new takeover. Preserve native prefix and validate '
        'original award. Compare teaching success and local stability. '
        'This changes both the observed anchor and time available to act.',
        gate='Proceed with earlier movement if half the cases have at least '
        'six of eight successful perturbations in addition to the teacher '
        'success, otherwise investigate movement capacity and sensing.'))


def anchor(m,x):
    m.policy.active = False
    d = np.zeros((32,5))
    d[:20] = m.policy.read(0,x)[0][:20]
    return d


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    earlier = _read(L.ROOT/'summary.json')['rows']
    seed = _read(L.PLAN)['seed']
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    a.max_steps = 1000000
    env = P.cache._env(a)
    m = P.T.motor('prior')
    rows,cuts = [],[]
    t = process_time()
    for i,r in enumerate(_read(P.ROOT/'summary.json')['rows']):
        if r['paid']:
            continue
        pt = _read(Path(r['f']))['points'][r['j']]
        w = pt['windows'][r['k']]
        when = w['t']
        args = (m.actor.gain,np.array(w['ticks'][0]['q']),np.array(w['pre'][-1]['q']),
                np.array(w['ticks'][0]['ref']),m.limits[0])
        k = r['panel']
        partner = P.PANELS[k].S if k!=1255 else P.F.N.S
        with (P.T.course(a),partner.enabled(a),P.S.C.NEAR.local.partner.enabled([]),
              P.F.guard.enabled(a) if k==1255 else nullcontext()):
            P.cache._replay(a,pt,0,when,P.R.O.advance)
            assert np.array_equal(a.joints,args[1])
            cuts.append(P.cache._Cut.capture(a,args))
            latch = P.V.table_contact(pt['events'],when)
            prior = P.V.J.direct(m.actor.gain,w['pre'][-1],w['ticks'],pt['actions'][when:])
            d = anchor(m,r['onset'])
            with P.V.referee(latch):
                ok,_,_ = P.V.C.teacher(env,np.stack([prior,d]),args)
                assert ok[0]==r['paid']
                z = P.V.C.learn(env,d,args,np.random.default_rng(seed+i))
            f = ROOT/f'case-{i:02}.json.gz'
            _write(f,dict(protocol=_hash(PLAN),drive=d.tolist(),lesson=z))
            rows.append(dict(index=i,launch=r['launch'],panel=k,latch=latch,anchor=bool(ok[1]),
                      paid=z['legal'],repeats=z['repeats'],robust=z['legal'] and z['repeats']>=6,
                      later=earlier[i]['legal'],later_robust=earlier[i]['robust'],digest=_hash(f)))
            print(i,z['legal'],z['repeats'],round(process_time()-t,1),flush=True)
    P.V.X._npz(DATA,state=[c.state for c in cuts],received=[c.received for c in cuts])
    stats = {k:sum(v[k] for v in rows) for k in ('anchor','paid','robust','later','later_robust')}
    print(stats)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=stats,
                                  fixture=_hash(DATA),cpu=process_time()-t))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
