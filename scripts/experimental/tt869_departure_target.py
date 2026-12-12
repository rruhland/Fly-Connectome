"""Compare two camera feedback times for learning crossing height."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt867_clearance_transfer as V
from .tt4_transfer_trial import _read,_write,_hash

X,H = V.X,V.H
D,L = H.H,H.H.L
ROOT = Path('artifacts/tt869_departure_target')
PLAN = ROOT/'protocol.json'
KEYS = ('late','early','early_wins','early_reset')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(v.__file__) for v in (V,X,H,D,D.V,D.B,L)]
    files += [Path(__file__),V.PLAN,V.ROOT/'summary.json',H.ROOT/'summary.json',D.PLAN,
              D.ROOT/'rows.json.gz',L.PLAN]
    files.extend(Path(f) for group in _read(L.PLAN)['sources'] for f in group)
    files.extend(X.path(n,i,'trio') for n in range(2) for i in range(12))
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT834 ridge and features held fixed. Compare late TT836 target '
        'with first visible outbound packet after departure between -1.25 '
        'and -.60 m using same simple horizontal drag adjustment as forecast. '
        'Only after award. Historical TT830 then TT850, predict before update. '
        'Freeze both full models at TT830 exit for transfer to new motor. '
        'Compare to first-order physics, no fault labels and fresh per game. '
        'Score against real net contacts from events held out of readout. '
        'Check matched false alarms via clipped-flight count before the '
        'same number of false positives. TT850 openings and TT834 early '
        'target distribution inspected. No risk threshold selection.',
        gate='New early supervision must catch more net touches at the prior '
        'false alarm count on TT850 and on TT830 last three, with no '
        'decrease on actual net faults, plus lower forecast error on visible '
        'early packets than reset. No motor action for this comparison.'))


def early(packets):
    for _,x in packets:
        if -1.25<=x[1]<=-.60 and x[4]>.85:
            t = -x[1]*(1.-.055*x[1])/x[4]
            return float(x[2]+t*(x[5]-4.905*t))


def stream():
    prior = iter(_read(D.ROOT/'rows.json.gz'))
    old = D.D.Motor()
    new = X.M.Motor()
    models = {k:D.V.Readout() for k in KEYS}
    for n,group in enumerate(_read(L.PLAN)['sources']+[
            [str(X.path(j,i,'trio')) for i in range(12)] for j in range(2)]):
        for i,f in enumerate(group):
            models['early_reset'] = D.V.Readout()
            m = old if n<4 else new
            for j,p in enumerate(_read(Path(f))['points']):
                for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                    record = next(prior) if n<4 else None
                    if n>=4:
                        m.policy.read(0,w['ticks'][0]['x'])
                    primary = D.predictions(m,w,c['eligibility'])
                    if not primary:
                        continue
                    base,u,radius = primary
                    pred = {key:float(base+model.estimate(u)) for key,model in models.items()}
                    pred['physical'] = float(base)
                    paid = c['legal']
                    packets = [(t,x) for t,x in w.get('outgoing',[]) if t<=c['t']]
                    y = early(packets)
                    clip = any(e['kind']=='separation' and e.get('collider')=='net' and
                               w['t']<e['step']<=c['t']+1 for e in p['events'])
                    if record:
                        assert pred['late']==record['pred'][-1] and clip==record['net']
                    for key,model in models.items():
                        if n>=4 and key!='early_reset' or key=='early_wins' and not paid:
                            continue
                        target = D.sight(packets) if key=='late' else y
                        if target is not None:
                            model.learn(u,np.clip(target-pred[key],-.35,.35),paid)
                    yield dict(n=n,i=i,j=j,k=k,paid=paid,clip=clip,radius=radius,y=y,pred=pred)
    assert next(prior,None) is None


def stats(rows):
    fp = sum(not r['clip'] and r['pred']['late']<D.CUT for r in rows)
    out = {}
    for key in ('physical',*KEYS):
        hits = []
        wrong = 0
        for r in sorted(rows,key=lambda r:r['pred'][key]):
            if r['clip']:
                hits.append(r)
            else:
                wrong += 1
                if wrong>fp:
                    break
        sel = [r for r in rows if r['pred'][key]<D.CUT]
        out[key] = dict(alerts=len(sel),clips=sum(r['clip'] for r in sel),matched=len(hits),
            faults=sum(not r['paid'] for r in hits),
            mae=float(np.mean([abs(r['y']-r['pred'][key]) for r in rows if r['y'] is not None])))
    return dict(n=len(rows),contacts=sum(r['clip'] for r in rows),fp=fp,results=out)


def run():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    start = process_time()
    rows = list(stream())
    f = ROOT/'rows.json.gz'
    _write(f,rows)
    reports = [stats([r for r in rows if 0<r['n']<4]),stats([r for r in rows if r['n']>=4])]
    def test(s):
        a,b = s['early'],s['late']
        return a['matched']>b['matched'] and a['faults']>=b['faults'] and a['mae']<s['early_reset']['mae']
    ok = all(test(r['results']) for r in reports)
    print(reports,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=_hash(f),reports=reports,
                                   cpu=process_time()-start,advance=ok))


if __name__=='__main__':
    globals()[sys.argv[1]]()
