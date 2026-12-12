"""Use later camera clearance and next award to evaluate risk across two exchanges."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt830_low_sighting as L, tt816_flight_history as V
from .tt4_transfer_trial import _read,_write,_hash

D,B = V.D,V.B
ROOT = Path('artifacts/tt834_net_margin')
PLAN = ROOT/'protocol.json'
ROLES = ('physical','reset','wins','faults','locked','carry')
CUT = 1.06


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(v.__file__) for v in (L,V,D,B,B.H.C,D.N.W)]
    files += [Path(__file__),L.PLAN,B.H.MODEL]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Historical TT806 and TT811. 16 of 21 net clips with legal '
        'arm returns and a reply preceded a fault in exploration. At +10 '
        'forecast one issued movement. Estimate crossing height under gravity '
        'with first-order drag. Learn residual from optical observations '
        'at the net after the shot, fourfold weighting of mistakes. Native '
        'net separations for diagnosis only, including failures and successful '
        'net rolls. Attribute next mistake only to an answered legal arm shot '
        'in the same point. Compare unchanged estimate, carry, reset each '
        'game, positive, negative and locked after panel one. No motor tests.',
        gate='For an intervention require at least six actual contacts with '
        'the net on alerts below 1.06 m in first 30 attempts across all four '
        'panels, at least two panels contributing and at least four combined '
        'faults now or immediately following a flagged clip. Limit to 100 '
        'alerts in first 30. Prefer carry if it passes with lower visible '
        'error, more net clips than reset and at least as many as physical '
        'on last three panels. Otherwise physical if it passes.'))


def sight(packets):
    near = [x for t,x in packets if -.28<x[1]<=0 and x[4]>1. and x[2]>.78]
    if near:
        x = near[-1]
        t = -x[1]/x[4]
        return float(x[2]+t*(x[5]-4.905*t))


def forecast(x,z):
    y = x[1]+z[0]*x[4]
    h = x[2]+z[0]*(x[5]-4.905*z[0])
    t = -y*(1.-.055*y)/max(z[19],1.)
    return float(np.clip(h+t*(z[20]-4.905*t),.55,2.))


def predictions(m,w,e):
    if not e or e.get('slow'):
        return
    a,b = w['ticks'][9:11]
    x,body = b['x'],(b['q'],a['q'],b['ref'])
    d,note = m.readout(D.C.Memory('carry'),x,*body,m.policy.read(10,x)[0][10:])
    assert note=={k:v for k,v in e.items() if k!='clock'}
    _,path,off,_ = D.N.W.feature(m,x,*body,d)
    z = B.H.C.strike(np.array(x)[None],m.mapper.predict(path)[None])[0]
    base = forecast(x,z)
    _,feat = B.estimate(x,z)
    return base,np.r_[feat,(base-1.25)*4.],float(np.linalg.norm(off))


def stream():
    models = {k:V.Readout() for k in ROLES[1:]}
    m = D.Motor()
    for n,group in enumerate(_read(L.PLAN)['sources']):
        for i,file in enumerate(group):
            models['reset'] = V.Readout()
            for j,p in enumerate(_read(Path(file))['points']):
                for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                    primary = predictions(m,w,c['eligibility'])
                    pred,radius = None,None
                    if primary:
                        base,u,radius = primary
                        pred = [base]+[base+model.estimate(u) for model in models.values()]
                    paid = c['legal']
                    y = sight(w.get('outgoing',[]))
                    if primary and y is not None:
                        for idx,(key,model) in enumerate(models.items(),1):
                            if key=='wins' and not paid or key=='faults' and paid or key=='locked' and n:
                                continue
                            model.learn(u,np.clip(y-pred[idx],-.35,.35),paid)
                    net = any(e['kind']=='separation' and e.get('collider')=='net' and
                              w['t']<e['step']<=c['t']+1 for e in p['events'])
                    following = p['credit'][k+1]['legal'] if k+1<len(p['credit']) else None
                    yield dict(n=n,i=i,j=j,k=k,first30=p['opening_count']+k<30,
                        paid=paid,net=net,following=following,pred=pred,radius=radius,y=y)


def stats(rows):
    clips = [r for r in rows if r['net']]
    reply = [r for r in clips if r['paid'] and r['following'] is not None]
    visible = [r for r in rows if r['pred'] and r['y'] is not None]
    s = {}
    for i,key in enumerate(ROLES):
        sel = [r for r in rows if r['pred'] and r['pred'][i]<CUT]
        hits = [r for r in sel if r['net']]
        risk = [r for r in hits if not r['paid'] or r['following'] is False]
        s[key] = dict(n=len(sel),net=len(hits),panels=len(set(r['n'] for r in hits)),risk=len(risk),
            own=sum(not r['paid'] for r in hits),win=sum(r['paid'] for r in sel),
            mae=float(np.mean([abs(r['y']-r['pred'][i]) for r in visible])))
    return dict(n=len(rows),clips=len(clips),reply=len(reply),next_fault=sum(not r['following'] for r in reply),
                visible=len(visible),scores=s)


def run():
    for f in (PLAN,L.PLAN):
        assert all(_hash(Path(k))==h for k,h in _read(f)['pins'].items())
    start = process_time()
    rows = list(stream())
    allrows = stats(rows)
    early = stats([r for r in rows if r['first30']])
    later = stats([r for r in rows if r['n']])
    def gate(key):
        s = early['scores'][key]
        return s['n']<=100 and s['net']>=6 and s['panels']>=2 and s['risk']>=4
    s = later['scores']
    learned = (gate('carry') and s['carry']['mae']<min(s[k]['mae'] for k in ('reset','physical'))
               and s['carry']['net']>s['reset']['net'] and s['carry']['net']>=s['physical']['net'])
    choice = 'carry' if learned else 'physical' if gate('physical') else None
    print(allrows['clips'],allrows['reply'],allrows['next_fault'],early,choice)
    _write(ROOT/'rows.json.gz',rows)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=_hash(ROOT/'rows.json.gz'),
        all=allrows,early=early,later=later,choice=choice,cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
