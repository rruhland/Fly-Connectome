"""Test a short-return warning learned from public experience on another roster."""
from pathlib import Path
from unittest.mock import patch
from time import process_time
import sys
import numpy as np
from . import tt763_effect_check as E
from .tt4_transfer_trial import _read,_write,_hash

G,K,W = E.G,E.K,E.W
B,P,V,O,S,A = G.B,G.P,W.V,W.O,W.S,W.A
ROOT = Path('artifacts/tt764_depth_response')
PLAN = ROOT/'protocol.json'


def prior():
    m = G.Motor()
    learner = K.Learner()
    n = 0
    for r in _read(G.ROOT/'summary.json')['rows'][:12]:
        assert r['case']['name']=='closing'
        for pt in _read(G.path(r['case']))['points']:
            for w in pt['windows']:
                y = K.target(w.get('outgoing',[]))
                if y is not None:
                    learner.update(K.features(m,w)[1],y-E.REF)
                    n += 1
    assert n==212
    return learner


def eligible(x):
    return 0.<60*(-1.53-x[1])/x[4]<=8.5 and not W.flagged(x)


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    src = E.ROOT/'summary.json'
    assert _read(src)['short']['advance']
    files = [Path(__file__),Path(W.__file__),Path(K.__file__),G.ROOT/'summary.json',
             W.PLAN,E.PLAN,src,B.PLAN,B.ROOT/'summary.json']
    for r in _read(G.ROOT/'summary.json')['rows'][:12]:
        files.append(G.path(r['case']))
    m,learner = P.Motor(),prior()
    cases = []
    for i,h in enumerate(_read(B.ROOT/'summary.json')['results']['frozen']['files']):
        f = B.ROOT/f'frozen-{i:02}.json.gz'
        assert _hash(f)==h
        files.append(f)
        for j,pt in enumerate(_read(f)['points']):
            legs = []
            for k,w in enumerate(pt['windows']):
                if eligible(w['ticks'][10]['x']) and (learner.predict(K.features(m,w)[1])+E.REF)[1]<.5:
                    legs.append(k)
            if legs:
                cases.append(dict(parent=i,point=j,legs=legs,file=str(f),
                                  cost=pt['windows'][legs[-1]]['t']+400*len(legs)))
    _write(PLAN,dict(jobs=V.assign(cases),pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT756 frozen actual native history. Use first 212 TT761 public observations '
        'from closing games for TT762 prior. Test all predicted y<.50 on independent launches '
        'excluding TT758 wide and <=0 or >8.5 tick cases. Threshold chosen after seeing TT763 '
        'risk counts on legal shots. Include faults here. Request +.25m/s normal velocity '
        'through contact via a bounded inverse, compare reverse, reissue all tapes. No '
        'privileged input or candidate ranking. Measure legal and actual landing in diagnosis.',
        gate='Use for service of shallow returns if median landing goes >=80mm deeper on '
        'joint wins and short landings (<.38m) decrease >=4 with no net legal loss, <=1 '
        'loss and greater median depth gain than opposite. For legal alone require >=3 net '
        'saves with <=1 loss and better than opposite.'))


def boost(m,t,path):
    mat,_ = W.L.system(m,t,path)
    b = []
    for i in range(round(t)-1,round(t)+2):
        if 1<=i<=10:
            n = m.mapper.predict(path[i])[0,3:]
            b.append(np.r_[.25*(i-t)/60.*n*np.sign(n[1]),np.zeros(3)])
    return W.L.bounded(mat,np.concatenate(b)).reshape(10,5)


def branch(m,pt,k):
    a = S.M.WORLD[0][0]
    w,c = pt['windows'][k],pt['credit'][k]
    x = w['ticks'][10]['x']
    assert eligible(x)
    pred = m.lesson.predict(K.features(m,w)[1])+E.REF
    assert pred[1]<.5
    d,e,_,r = W.decode(m,w)
    assert e==c['eligibility']
    tick = w['ticks']
    _,t,path = m.predict(x,tick[10]['q'],tick[9]['q'],tick[10]['ref'],d)
    u = boost(m,t,path)
    case = dict(leg=k,arrival=A.receipts.arrival(pt['events'],pt['placements']['delivered'][k]))
    state = O.save(a)
    results = []
    for sign in (0,1,-1):
        b = V.N.execute(case,state,tick[9:11],d+sign*u,m.actor,True)
        if sign==0:
            n = min(len(tick)-10,len(b['tape']))
            start = w['t']+10
            assert n>0 and b['tape'][:n]==pt['actions'][start:start+n] and b['legal']==c['legal']
        results.append(b)
    O.load(a,state)
    return dict(case,pred=pred.tolist(),results=results)


def report():
    p = W.check()
    files = [ROOT/V.path(c).name for c in sum(p['jobs'],[])]
    trials = [_read(f) for f in files]
    assert all(t['protocol']==_hash(PLAN) for t in trials)
    rows = sum((t['rows'] for t in trials),[])
    stats = W.stats(rows,True)
    stats.pop('advance')
    y = np.array([[a['landing'][1] if a['legal'] else np.nan for a in r['results']] for r in rows])
    delta = y-y[:,:1]
    shift = np.nanmedian(delta,axis=0)
    short = (y<.38).sum(0)
    a,b,c = stats['legal']
    safe = stats['lost'][1]<=1
    stats.update(median_shift=shift.tolist(),short=short.tolist(),common=np.isfinite(delta).sum(0).tolist(),
        depth_pass=bool(safe and b>=a and shift[1]>=.08 and shift[1]>shift[2] and short[1]+4<=short[0]),
        legal_pass=bool(safe and b>=a+3 and b>c))
    print(stats)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=['original','boost','reverse'],stats=stats,
        cpu=sum(t['cpu'] for t in trials),files={f.name:_hash(f) for f in files}))


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='design':
        design()
    else:
        with patch.multiple(W,ROOT=ROOT,PLAN=PLAN,branch=branch):
            if cmd=='report':
                report()
            else:
                lesson = prior()
                with patch.object(P.Motor,'lesson',lesson,create=True):
                    W.run(int(cmd))
