"""Learn early kinematic failure warnings from successes and errors on lateral play."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt942_right_signal as T,tt908_right_learning as U
from .tt4_transfer_trial import _read,_write,_hash

A,R,G = T.A,T.R,T.G
ROOT = Path('artifacts/tt944_posture_warning')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(T.PLAN)
    files = [Path(__file__),T.PLAN,T.ROOT/'summary.json',R.PLAN,U.PLAN,Path(U.__file__)]
    seen = set()
    jobs = []
    for tag,src,name,ids in [('old',R,'trio',range(12)),('expanded',U,'carry',range(12)),
                             ('trio',T.H,'trio',range(12)),('combined',G,'combined',G.INDICES)]:
        for i in ids:
            f = src.ROOT/f'{name}-{i:02}.json.gz'
            files.append(f)
            z = _read(f)
            pts = [z['point']] if tag!='combined' else z['points']
            for j,pt in enumerate(pts):
                assert pt['card']['id'] not in seen
                seen.add(pt['card']['id'])
                jobs.append(dict(tag=tag,f=str(f),i=i,j=j))
    pins = p['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,jobs=jobs,
        method='At the actual impact of earlier TT942 controls the wrist '
        'flexion angle was low on multiple short failed approaches. '
        'Check at +4 whether current estimated encoder path anticipates '
        'this deficit. Measure all five angles at estimated arrival, '
        'capped at the ten control prediction horizon. Fit individual '
        'thresholds by fault coverage minus twice lost wins on TT894 and '
        'TT919 right cues including slower approaches. Compare the best '
        'individual feature with the suggested wrist direction and '
        'rotated feedback. Test transfer without refitting to the two '
        'other courses TT874 base and TT908 carry. Earlier experience '
        'includes TT934 on the same TT908 starts with a different partner. '
        'Separate launch groups, historical diagnosis only.',
        gate='For a causal test of raising wrist flexion require its '
        'forecast to flag >=5 faults, <=2 wins, at least one fault in '
        'each test group, and positive net against rotated labels. '
        'Otherwise reject this trigger.'))


def features(m,x,q,prev,ref,d):
    t = np.clip(2*R.W.key(x)[0],1.,10.)
    path = m.predict(x,q,prev,ref,d[4:14])[2]
    i = min(9,int(t))
    return (path[i]+(t-i)*(path[i+1]-path[i])).tolist()


def rows(m,jobs):
    for job in jobs:
        z = _read(Path(job['f']))
        tag = job['tag']
        pt = z['points'][job['j']] if tag=='combined' else z['point']
        for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
            if not R.right(w['ticks'][0]['x']):
                continue
            e = c['eligibility']
            m.policy.active = bool((e.get('right' if tag=='combined' else 'route') or {}).get('use'))
            prev = np.array(w['pre'][-1]['q'])
            for j,v in enumerate(w['ticks'][:5]):
                q,x,ref = np.array(v['q']),v['x'],np.array(v['ref'])
                if x is not None and x[4]<-.85:
                    d = m.policy.read(j,x)[0]
                u = m.actor.act('optical',d[j],q,prev,ref,m.limits)
                assert u.tolist()==pt['actions'][w['t']+j]
                if j==4:
                    assert x is not None and x[4]<-.85
                    yield dict(job=job,k=k,paid=c['legal'],q=features(m,x,q,prev,ref,d))
                prev = q


def fit(rows,j,sign,rotate=False):
    y = np.array([1 if not r['paid'] else -2 for r in rows])
    x = np.array([sign*r['q'][j] for r in rows])
    if rotate:
        y = np.roll(y,1)
    v = sorted(set(x))
    cuts = [v[0]]+[(a+b)/2 for a,b in zip(v,v[1:])]+[v[-1]+1.e-6]
    score,cut = max((int(sum(y[x<t])),-float(t)) for t in cuts)
    return dict(j=j,sign=sign,t=-cut,score=score)


def alert(h,q):
    return bool(q[h['j']]*h['sign']<h['t'])


def grade(h,s):
    y = [r for r in s if alert(h,r['q'])]
    lost = sum(r['paid'] for r in y)
    return dict(n=len(s),paid=sum(r['paid'] for r in s),lost=lost,faults=len(y)-lost,net=len(y)-3*lost,
        groups=sorted({r['job']['tag'] for r in y if not r['paid']}))


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    t = process_time()
    r = list(rows(G.motor('combined'),p['jobs']))
    train = [v for v in r if v['job']['tag'] in ('trio','combined')]
    test = [v for v in r if v not in train]
    assert len(test)==60 and len(train)==29
    pool = [fit(train,j,s) for j in range(5) for s in (1,-1)]
    rules = dict(wrist=fit(train,3,1),best=max(pool,key=lambda h:h['score']),rotate=fit(train,3,1,True))
    result = {k:dict(train=grade(h,train),test=grade(h,test)) for k,h in rules.items()}
    v = result['wrist']['test']
    ok = v['faults']>=5 and v['lost']<=2 and len(v['groups'])==2 and v['net']>result['rotate']['test']['net']
    print(rules,result,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=r,rules=rules,result=result,advance=ok,cpu=process_time()-t))


if __name__=='__main__':
    globals()[sys.argv[1]]()
