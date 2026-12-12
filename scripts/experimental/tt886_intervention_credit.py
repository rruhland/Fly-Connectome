"""Learn which small native intervention helps for a predicted contact error."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np
from . import tt885_repair_contrast as K
from .tt4_transfer_trial import _read,_write,_hash

A,N,D,E = K.A.A,K.A.N,K.D,K.E
W = N.W
ROOT = Path('artifacts/tt886_intervention_credit')
PLAN = ROOT/'protocol.json'
ROLES = ('old','center','lift','brake')


def cases(m):
    for i,digest in enumerate(_read(K.B.AUDIT)['result']['files']):
        f = E.path('carry',i)
        assert _hash(f)==digest
        yield i,f,_read(f)


def choose(m,pt,k):
    w,c = pt['windows'][k],pt['credit'][k]
    z = A.predict(m,w,c['eligibility'])
    if z is None or max(z[1]) < -1.:
        return None
    return z[1]


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    m = D.X.M.Motor()
    files = [Path(b.__file__) for b in (K,A,N,D,E,D.X.M,W,W.L,W.V,W.V.N,W.O,N.B,N.R)]
    files += [Path(__file__),K.B.AUDIT,E.PLAN,A.PLAN]
    jobs = []
    for i,f,g in cases(m):
        files.append(f)
        for j,pt in enumerate(g['points']):
            legs = [k for k in range(len(pt['credit'])) if pt['opening_count']+k<30 and choose(m,pt,k)]
            if legs:
                jobs.append(dict(file=str(f),parent=i,point=j,legs=legs,
                    cost=pt['windows'][legs[-1]]['t']+500*len(legs)))
    print(sum(len(c['legs']) for c in jobs),flush=True)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        roles=ROLES,jobs=W.V.assign(jobs),
        method='Train an action preference from matched actual awards. TT872 '
        'ordinary first thirty, at least one estimated error within one '
        'normalized unit of the edge or worse. Known 50 alerts with 9 faults. '
        'At +10 try original, TT758 centering by 35 mm, TT835 lift and TT758 '
        'braking by .25 m/s regardless of which margin triggered. Always '
        'reissue four tapes before credit. Assign to most restrictive predicted '
        'margin. For each action within each class, accumulate gains minus '
        'lost wins against original. Use the largest positive score, ties '
        'prefer corresponding direction then first. Score before each update '
        'as well as final fit, compare with predicted direction alone. '
        'Diagnostic on old starts, no deployment or qualification credit.',
        gate='Seek >=4 possible fault rescues in union, and >=3 net in '
        'final fit with <=2 lost wins and no lost paid opening to test '
        'transfer. Stop this action bank if either fails. No lookup tuning.'))


def shifts(m,x,body,d):
    t,path,off,_ = W.feature(m,x,*body,d)
    r = float(np.linalg.norm(off))
    scale = 1./max(1.e-10,r)
    center = W.response(m,t,path,off*scale,0.)[1]
    lift = N.response(m,x,*body,d)[0]
    brake = W.response(m,t,path,np.zeros(3),4.)[1]
    return [np.zeros_like(d),center,lift,brake]


def branch(m,pt,k):
    a = W.S.M.WORLD[0][0]
    w,c = pt['windows'][k],pt['credit'][k]
    v = choose(m,pt,k)
    h = w['ticks'][9:11]
    x,body = h[1]['x'],(h[1]['q'],h[0]['q'],h[1]['ref'])
    d = m.readout(D.J.C.Memory('carry'),x,*body,m.policy.read(10,x)[0][10:])[0]
    case = dict(leg=k,arrival=W.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k]))
    state = W.O.save(a)
    results = [W.V.N.execute(case,state,h,d+u,m.actor,True) for u in shifts(m,x,body,d)]
    W.O.load(a,state)
    n = min(len(w['ticks'])-10,len(results[0]['tape']))
    t = w['t']+10
    assert n>0 and results[0]['tape'][:n]==pt['actions'][t:t+n] and results[0]['legal']==c['legal']
    return dict(case,margins=v,role=int(np.argmax(v))+1,first=not k+pt['opening_count'],results=results)


def select(score,role):
    return int(role if score[role]>0 and score[role]==max(score) else np.argmax(score))


def fit(rows):
    scores = np.zeros((4,4),int)
    decisions = []
    for r in rows:
        a = r['role']
        y = np.array([b['legal'] for b in r['results']],int)
        decisions.append(select(scores[a],a))
        scores[a] += y-y[0]
    return scores,decisions


def read(p):
    files,records = {},[]
    for c in sorted(sum(p['jobs'],[]),key=lambda r:(r['parent'],r['point'])):
        f = ROOT/W.V.path(c).name
        z = _read(f)
        assert z['protocol']==_hash(PLAN) and z['source']==c
        files[f.name] = _hash(f)
        records.append(z)
    return files,records,[r for z in records for r in z['rows']]


def report():
    files,records,rows = read(W.check())
    scores,seq = fit(rows)
    y = np.array([[b['legal'] for b in r['results']] for r in rows])
    a = np.array([r['role'] for r in rows])
    rule = [select(s,i) for i,s in enumerate(scores)]
    group = np.arange(len(y))
    q = np.column_stack([y,y[group,a],y[group,seq],y[group,np.array(rule)[a]],y.any(1)])
    first = np.array([r['first'] for r in rows])
    saved = (~q[:,:1]&q).sum(0)
    lost = (q[:,:1]&~q).sum(0)
    opening = (q[:,:1]&~q&first[:,None]).sum(0)
    ok = saved[-1]>=4 and saved[-2]-lost[-2]>=3 and lost[-2]<=2 and not opening[-2]
    print(scores,rule,saved,lost,opening,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,rule=rule,scores=scores.tolist(),
        roles=[*ROLES,'direction','sequential','fitted','oracle'],saved=saved.tolist(),lost=lost.tolist(),
        opening=opening.tolist(),n=len(y),legal=q.sum(0).tolist(),advance=bool(ok),cpu=sum(z['cpu'] for z in records)))


if __name__=='__main__':
    cmd = sys.argv[1]
    with patch.multiple(W,ROOT=ROOT,PLAN=PLAN,P=SimpleNamespace(H=W.P.H,Motor=D.X.M.Motor),branch=branch):
        globals()[cmd]() if cmd in ('design','report') else W.run(int(cmd))
