"""Account for measured receipts, trajectory predictions and the public players."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2081_depth_games as P, tt2071_guard_audit as A
from . import tt1781_depth_cue as D
from .tt4_transfer_trial import _read,_write

ROOT = Path('artifacts/tt2082_depth_audit')
F,J = P.F,P.R.A


def receipts(p):
    d = p['placements']['delivered']
    req = p['placements']['requested'][1:len(d)]
    for k,(r,t,b) in enumerate(zip(req,d[1:],J.A.A.G.offers(p),strict=True),1):
        kind = P.partner.request(p['card'],k,d[k-1].get('receive_line'))
        assert r.get('family',kind)==kind
        note = r.get('preview') or {}
        proof = None
        if 'family' in note:
            assert note['family']==kind and note['qualified_candidates']>0
            cert = note['reach_certificate']
            sep = next(e for e in p['events'] if e.get('collider')=='rival_racket' and
                       e['time']>=t['far_contact']['time'])
            assert sep['time']<t['near_bounce']['time'] and cert['inward_mps']>0
            err = lambda x,y:float(np.linalg.norm(np.subtract(x,y)))
            proof = dict(atlas=cert['atlas'],departure_error=err(note['predicted_departure'],sep['velocity']),
                spin_error=err(note['predicted_departure_spin'],sep['spin']),
                bounce_error=err(cert['predicted_bounce'],t['near_bounce']['location']))
        x,h = J.A.A.V.flight(p['windows'][k]['ticks'][0]['x'])[:2]
        contact = t.get('near_contact')
        departure = None
        if contact:
            end = d[k+1]['far_contact']['time'] if k+1<len(d) else np.inf
            departure = next((e['velocity'] for e in p['events'] if e.get('collider')=='learner_racket'
                              and contact['time']<=e['time']<end),None)
        depth = D.Depth().estimate(p['windows'][k]['ticks'][0]['x'])
        yield dict(contact_height=contact['ball'][2] if contact else None,departure=departure,
            lead=t['near_bounce']['step']-p['windows'][k]['t'],public_depth=depth,launch=p['card']['id'],leg=k,family=kind,sector=r['selected_sector'],
            proof=proof,goal=r.get('bounce_goal'),optical_height=float(h),wide=bool(abs(x)>.2),**b)


def report():
    with P.study():
        s = J.report()
    baseline = A.ROOT/'summary.json'
    old = _read(baseline)
    paths = [Path(__file__),Path(P.__file__),Path(P.partner.__file__),Path(D.__file__),baseline]
    for mode,d in s['summary'].items():
        rows,missing = [],[]
        for i in range(12):
            src = P.R.ROOT/mode/f'fixed-{i:02}.json.gz'
            paths.append(src)
            g = _read(P.ROOT/mode/src.name)
            assert g['points'][0]['shot']==_read(src)['points'][0]['shot']
            assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
            for p in g['points']:
                rows.extend(receipts(p))
                if p['reason']=='opponent_miss':
                    missing.append(p['card']['id'])
        assert d['stats']['total']==len(rows)+len(missing)
        assert J.A.A.G.stats(rows)==d['bounce']
        d.update(receipts=rows,missing=missing,families={})
        d['first_cue'] = D.grade([dict(depth=r['v']['depth'],raw=r['public_depth'],lead=r['lead'],paid=r['paid'])
                                   for r in rows],'raw')
        for name in ('regular','depth','arc'):
            group = [r for r in rows if r['family']==name]
            d['families'][name] = dict(earned=J.A.A.G.M.grade(group),
                shaped=sum(r['proof'] is not None for r in group),
                fallback=sum(r['proof'] is None and name!='regular' for r in group),
                deep=sum(r['v']['depth']>=1.1 for r in group),
                contact_high=sum((r['contact_height'] or 0)>=1.25 for r in group),
                optical_high=sum(r['optical_height']>=1.27 for r in group))
    s['pins'].update(F.W.T.G.B.A.pins(paths))
    online = s['summary']['online']
    b = online['bounce']
    rise = old['summary']['online']['bounce']['changes']['rise'][1]
    s['partner_passed'] = (b['deep'][1]>=3 and b['changes']['rise'][1]>=2*rise and
        2*b['multi'][1]>=b['earned'][1] and online['rate']>=.99)
    return s


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['net'],s['partner_passed'],s['passed'])
    for k,d in s['summary'].items():
        print(k,d['stats'],d['rate'],d['families'])
    print(s['summary']['online']['bounce'])
