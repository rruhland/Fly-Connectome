"""How much of TT1502 was solvable by a prior physical movement or wrist law?"""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import tt1502_spinning_transfer as L, tt1515_wrist_servo as S
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1504_coverage')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'cuts.npz'
T,A,C = L.T,L.T.A,L.T.C
D,P = T.D,T.P


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(S.ROOT/'summary.json')
    fixed = S.choose(s['rows'],dict(launch=-1,release='held'))
    with np.load(L.BANK) as f:
        bank = dict(f)
    assert all(a['prefix']==b['prefix'] for a,b in zip(s['rows'],_read(T.R.B.ROOT/'summary.json')['rows'],strict=True))
    legal = np.array([r['legal'] for r in s['rows']])
    cases = []
    for i,h in enumerate(_read(L.ROOT/'prior.json')['files']):
        f = L.ROOT/f'prior-{i:02}.json.gz'
        assert _hash(f)==h
        for j,pt in enumerate(_read(f)['points']):
            for r in D.B.point_rows(pt,i,'tt1502'):
                if not r['leg'] or r['family']=='other':
                    continue
                t = pt['windows'][r['leg']]['ticks'][0]
                key = A.key(t,_read(L.PLAN)['fixed'])
                picks = []
                for z in legal.transpose(1,0,2):
                    y = np.c_[bank['y'][:,0],z]
                    picks.append(L.V.choose(key,bank['x'],y,np.ones(z.shape[1],bool))[1])
                cases.append(dict(i=i,j=j,k=r['leg'],f=str(f),paid=r['paid'],launch=r['launch'],
                    family=r['family'],prefix=r['prefix'],picks=picks,
                    library=L.pick(bank,_read(L.PLAN)['fixed'],t['x'],t['q'])))
    files = [Path(m.__file__) for m in (L,T,S,C,D,A,L.V,P,P.E)]
    files += [Path(__file__),L.PLAN,L.BANK,L.ROOT/'prior.json',S.PLAN,S.ROOT/'summary.json',S.R.MODEL]
    files.extend(Path(r['f']) for r in cases)
    assert len(cases)==8
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        cases=cases,fixed=fixed,method='On every continuing TT1502 prior fast wing, '
        'score all TT1500 paths and TT1515 actions physically after reissuing the '
        'ordinary native point prefix. Check every original exit. Compare the deployed '
        'TT1502 rule to the highest total awards on each 32-action TT1515 bank and '
        'the TT1501 paired rule applied to the TT1515 training labels alone. '
        'Held TT1502 roster, historical after its ordinary outcomes became known. '
        'No new fitting by this result. Only a union by hindsight can see the test '
        'outcome. Report outcomes separately, seek >=2 net new saves without spoils '
        'for a direct alternative. No claim for streak or opponent coverage.'))


def run(slot):
    plan = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in plan['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    a.max_steps = 1000000
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    coef = S.R.Arm().coef
    center = _read(L.PLAN)['fixed']
    params = _read(S.PLAN)['params']
    with np.load(T.LIB) as f:
        paths = f['paths']
    cuts,rows = [],[]
    start = process_time()
    for i,r in enumerate(plan['cases']):
        pt = D.read(Path(r['f']))['points'][r['j']]
        w = pt['windows'][r['k']]
        t = w['ticks'][0]
        with P.T.course(a),L.O.S.enabled(a),P.S.C.NEAR.local.partner.enabled([]):
            end = C.B.L.prefix(a,pt,r['k'],0)
            c = P.cache._Cut.capture(a,D.args(w,m,0))
            latch = P.V.table_contact(pt['events'],end)
            C.check(a,sim,r,pt,w,c,latch)
            cuts.append(c)
            u = A.drive(t,A.fold(paths,A.side(t['x']),center),m.limits)
            z = D.score(a,sim,c,latch,u)
            y = [r['paid']]+z['legal'].tolist()
            b = [r['paid'],y[r['library']]]
            offers = []
            for mode in [0,1]:
                drive,gain = S.program(t['x'],m.limits,coef,params,bool(mode))
                c.restore(a)
                with P.V.referee(latch):
                    q = P.E.measure(sim,(gain,*c.args[1:]),drive)
                h = q['legal'].tolist()
                offers.append(h)
                b.extend([h[plan['fixed'][mode]],([r['paid']]+h)[r['picks'][mode]]])
            rows.append(dict(**r,latch=latch,sequence=y[1:],laws=offers,paid_by_rule=b))
            print(i,r['launch'],b,[sum(v) for v in [y[1:],*offers]],flush=True)
    P.V.X._npz(DATA,state=[c.state for c in cuts],received=[c.received for c in cuts])
    names = ['prior','library','target','local_target','servo','local_servo']
    y = np.array([r['paid_by_rule'] for r in rows])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),data=_hash(DATA),names=names,rows=rows,
        legal=y.sum(0).tolist(),saved=(~y[:,:1]&y).sum(0).tolist(),lost=(y[:,:1]&~y).sum(0).tolist(),
        cpu=process_time()-start))
    print(names,y.sum(0))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
