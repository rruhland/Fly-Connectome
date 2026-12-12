"""Separate optical transfer from changes in which incoming balls were experienced."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import tt775_online_clock as C
from .tt4_transfer_trial import _read,_write,_hash

H = C.H
ROOT = Path('artifacts/tt776_clock_transfer')
PLAN = ROOT/'protocol.json'
ROLES = ('analytic','positive','negative','uniform','carry')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(C.__file__),Path(H.__file__),C.PLAN,H.PLAN,C.G.L.PLAN,
             C.G.L.ROOT/'summary.json',H.D.ROOT/'summary.json',H.D.PLAN]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Use TT775 actual carry stream only for all learning variants. Before each '
        'new start evaluate every model on that game in TT756 without updating on it. '
        'Compare against reset where each model begins empty, and against learning as '
        'the actual game progresses. Accumulate wins only, faults only, uniform awards, '
        'and fourfold fault weight on identical experiences. Measure earlier first four '
        'actual games after four starts and at the end. Probe transfer on TT754 inputs. '
        'Check identical native awards for known paired movements on TT756. Earlier '
        'TT774 and partial TT775 results seen. No additional motor qualification.',
        gate='Timing acquisition if carried first-pass MAE after four starts <75% of '
        'empty, with lower error on first five shots per start, earlier game timing MAE '
        'rise <=10% after all starts. Claim useful error feedback only if carry beats '
        'positive on both subgroup optical error and same-ball net rescues.'))


def metrics(predictions):
    error = np.array([v['error'] for v in predictions])
    y = [r for r in predictions if r['alt'] is not None]
    change = [r for r in predictions if r['use']]
    return dict(n=len(error),mae=float(error.mean()),tail_n=len(y),
        tail=float(np.mean([r['error'] for r in y])) if y else None,
        early=float(np.mean([r['error'] for r in predictions if r['i']<5])),
        changed=len(change),unknown=sum(r['alt'] is None for r in change),
        gains=sum(r['alt'] is True and not r['original'] for r in change),
        losses=sum(r['alt'] is False and r['original'] for r in change))


def predict(m,rows):
    out = []
    for i,r in enumerate(rows):
        v,action = m.predict(r['x'])
        out.append(dict(i=i,error=abs(v-r['y']),use=action,alt=r.get('alt'),original=r.get('original')))
    return out


def study(records,probes,other,role):
    m = H.Clock(role)
    before,within,first,early = [],[],[],[]
    for i,z in enumerate(records):
        if role=='carry':
            assert m.state()==z['start']
        test = predict(m,probes[i])
        if i>=4:
            before.extend(test)
        if i==4:
            early = predict(m,first)
        for j,r in enumerate(z['trace']):
            k = r['clock']
            if not k or k['target'] is None:
                continue
            if i<4:
                first.append(dict(x=k['x'],y=k['target']))
            else:
                v,_ = m.predict(k['x'])
                within.append(dict(i=j,error=abs(v-k['target']),use=False,alt=None))
            m.update(k['x'],k['target'],r['legal'])
        if role=='carry':
            assert m.state()==z['end']
    return dict(later=metrics(before),actual=metrics(within),earlier=[metrics(early),metrics(predict(m,first))],
                transfer=metrics(sum([predict(m,v) for v in other],[])),updates=m.n)


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    src = C.ROOT/'summary.json'
    r = _read(src)
    assert r['protocol']==_hash(C.PLAN)
    start = process_time()
    paths = [C.path('carry',i) for i in range(24)]
    assert [_hash(f) for f in paths]==r['results']['carry']['files']
    records = [_read(f) for f in paths]
    rows = list(H.data())
    x,y = [[[v for v in rows if v['key'][:2]==(k,i)] for i in range(24)] for k in H.D.SOURCES]
    out = {role:study(records,y,x,role) for role in ROLES}
    a,b = out['carry'],out['analytic']
    winner,base = a['later'],b['later']
    ok = (winner['mae']<.75*base['mae'] and winner['early']<base['early'] and
          a['earlier'][1]['mae']<=1.1*a['earlier'][0]['mae'])
    pos = out['positive']['later']
    faults = (winner['tail']<pos['tail'] and winner['gains']-winner['losses']>pos['gains']-pos['losses']
              and winner['unknown']==pos['unknown']==0)
    for k,v in out.items():
        print(k,v['later'],[round(w['mae'],3) for w in v['earlier']],v['transfer']['mae'])
    print(ok,faults)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),source=_hash(src),out=out,advance=ok,
                                    mistakes=faults,cpu=process_time()-start))


if __name__=='__main__':
    {'design':design,'run':run}[sys.argv[1]]()
