"""Audit actual far-delivered variation, fault attribution, and exercise support."""
import numpy as np
from collections import Counter

from . import tt551_rally_curriculum as T
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import rally_outcomes


OUT=T.ROOT/'physical-audit.json'


def optics(points):
    Y=[];Z=[];dist=[];counts=Counter()
    for g in points:
        offers=g['placements']['delivered'];grades=rally_outcomes(g['events'])
        if len(offers)!=len(grades) or len(g['counted_times'])!=sum(x['legal'] for x in grades):
            raise ValueError('Native score and active opponent ledger disagree')
        req=g['placements']['requested']
        Y.extend([r['target'] for r in req])
        counts.update(points=1,requests=len(req),delivered=len(offers),prefeed=int(not g['offers']),
                      undelivered_requests=len(req)-len(offers))
        counts[g['reason']]+=1
        if g['reason']=='arm_fault':counts[f"ending:{g['terminal']['reason']}"]+=1
        for a,b in zip(offers,grades):
            p=a['near_bounce']
            if p:
                vel=p.get('incoming') or p.get('velocity') or p.get('linear_velocity')
                Z.append([*p['location'][:2],None if vel is None else float(np.linalg.norm(vel))])
            q=a['near_contact']
            counts.update(legal=b['legal'],powered=b['powered'],touched=q is not None,
                          touched_fault=bool(q and not b['legal']),untouched_fault=bool(not q and not b['legal']))
            if q is not None:
                dist.append(float(np.linalg.norm(np.asarray(q['racket'])-q['location'])))
    def q(a):return np.quantile(a,[.1,.5,.9],axis=0).tolist() if len(a) else None
    return dict(counts=dict(counts),requested_q10_q50_q90=q(Y),
                actual_bounce_xy_q10_q50_q90=q([z[:2] for z in Z]),
                actual_available_bounce_speed_quantiles=q([z[2] for z in Z if z[2] is not None]),
                actual_contact_offset_m_quantiles=q(dist))


def lessons(points):
    W=[r for q in points for r in q.get('experiences',[])]
    assessed=[r for r in W if r['objective'] is not None]
    return dict(all_windows=len(W),paid=sum(r['legal'] for r in assessed),
                actual_training_rewards=len(assessed),material_windows=sum(r['material']>0 for r in assessed),
                applied_control_clocks=sum(r['applied'] for r in assessed),
                material_control_clocks=sum(r['material'] for r in assessed),
                unassigned=dict(Counter(r['disposition'] for r in W if r['objective'] is None)),
                mean_objective=float(np.mean([r['objective'] for r in assessed])) if assessed else None,
                max_parameter_shift=max((max(abs(v) for v in r['center']) for r in W),default=0.))


def run():
    p=T.seal()
    P=lambda name,role,ix:[T.verify(T.file(name,role,i))['point'] for i in ix]
    starter=[T._read(T.S.dest(r['index'],'stock'))['points'][0] for r in p['commission']]
    easy=P('commission','easy',range(len(starter)))
    ans=dict(protocol_sha256=_hash(T.PLAN),commission={'stock':optics(starter),'easy':optics(easy)})
    if T.RESULT.exists():
        res=_read(T.RESULT);ans['results_sha256']=_hash(T.RESULT)
        ans['practice']={};ans['test']={};ans['source_hashes']={}
        for role in res['course']:
            n=len(res['course'][role]['returns'])
            pts=P('practice',role,range(n))
            data=[]
            for i,q in enumerate(pts):
                if q['frozen_coefficients']!=T.Readout(data).params.tolist() or q['card']!=p['practice'][i]:
                    raise ValueError('Online actor coefficients are not accounted for by earlier actual points')
                data.extend(r for r in q['experiences'] if r['objective'] is not None)
            end=T.ROOT/f'endpoint-{role}.json'
            z=_read(end)
            if data!=z['rows'] or z['coefficients']!=T.Readout(data).params.tolist():
                raise ValueError('Frozen endpoint does not follow the chronological course')
            ans['source_hashes'].update({str(end):_hash(end),
                **{str(f):_hash(f) for f in (T.file('practice',role,i) for i in range(n))}})
            ans['practice'][role]=dict(all=optics(pts),lessons=lessons(pts),
                                       bins=[optics(pts[i:i+4]) for i in range(0,n,4)])
        for role in res['held']:
            pts=P('held',role,range(T.HELD))
            for i,q in enumerate(pts):
                if q['card']!=p['held'][i] or q['shot']!=p['shots'][str(q['card']['id'])]:
                    raise ValueError('Held assignment changed')
                if role!='stock' and q['frozen_coefficients']!=_read(
                        T.ROOT/f'endpoint-{role}.json')['coefficients']:
                    raise ValueError('Held model updated')
            ans['source_hashes'].update({str(f):_hash(f) for f in (T.file('held',role,i) for i in range(T.HELD))})
            ans['test'][role]=dict(all=optics(pts),compact=optics(pts[::2]),lateral=optics(pts[1::2]),
                                   windows=lessons(pts))
    _write(OUT,ans)
    print({r:q['counts'] for r,q in ans['commission'].items()},flush=True)


if __name__=='__main__':
    run()
