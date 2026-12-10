"""Compare settled live gain choices on exact shared public/physical TT580 receives."""
import numpy as np

from . import tt580_branchless_flight as F
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes


def difference(carried, other):
    for j,(a,b)in enumerate(zip(carried['points'],other['points'])):
        i=next((t for t,(u,v)in enumerate(zip(a['actions'],b['actions']))if u!=v),None)
        if i is None:
            if a['actions']!=b['actions']or a['events']!=b['events']:
                raise ValueError('Different physical outcome before any different signed action')
            continue
        def prior(p):return [e for e in p['events']if e['time']<=i/60.+1.e-9]
        if a['card']!=b['card']or a['shot']!=b['shot']or prior(a)!=prior(b):
            raise ValueError('Divergence did not begin on the same exact physical prefix')
        q=[];tags=[]
        for p in (a,b):
            w=next(z for z in reversed(p['windows'])if z['t']<=i)
            k=max(n for n,z in enumerate(p['placements']['delivered'])
                  if z['far_contact']and z['far_contact']['step']<=i)
            d=p['placements']['delivered'][k]
            tags.append(arrival(p['events'],d))
            s=rally_outcomes(p['events'])[k]
            v=next((r['measured']for r in p['score_feedback']if r['t']==w['t']),None)
            q.append(dict(legal=s['legal'],powered=s['powered'],leg=k,signed=p['actions'][i],
                          optical_departure=v,issued_window=w))
        x,y=[r['issued_window']for r in q]
        same=all(x[k]==y[k]for k in ('ctx','feature','axis','t','ticket'))
        if not same:raise ValueError('Competing actor did not start from same public cue/ticket')
        return dict(first_separation=i,point=j,same_cue=same,same_actual_incoming=tags[0]==tags[1],
                    preceding_signed_sha=digest_json(a['actions'][:i]),
                    largest_joint_change=float(np.max(np.abs(np.asarray(q[0]['signed'])-q[1]['signed']))),
                    carried=q[0],other=q[1],explores=[x['propensity']is not None,y['propensity']is not None])
    return None


def run():
    p=F.check();r=_read(F.RESULT)
    if r['protocol']!=_hash(F.PLAN):raise ValueError('Only settled matched online course')
    saved=[]
    for z in r['rows']:
        i=z['index'];out={}
        for role in ('frozen','reset','binary'):
            pa,pb=F.path('carried',i),F.path(role,i)
            a,b=_read(pa),_read(pb)
            v=difference(a,b)
            out[role]=dict(carried=a['returns'],other=b['returns'],physical=v,
                           files={str(pa):_hash(pa),str(pb):_hash(pb)})
        s0,s1=F.path('tt553',i),F.path('frozen',i)
        st,fr=[_read(f)for f in (s0,s1)]
        same=(len(st['points'])==len(fr['points'])and all(a[k]==b[k]
                for a,b in zip(st['points'],fr['points'],strict=True)
                for k in ('actions','events','placements')))
        saved.append(dict(id=z['id'],index=i,comparisons=out,
            retained_reference=dict(complete_signed_event_and_placement_parity_with_frozen=same,
                stock=st['returns'],frozen=fr['returns'],sources={str(s0):_hash(s0),str(s1):_hash(s1)})))
    _write(F.ROOT/'shared-gain-decisions.json',dict(protocol=_hash(F.PLAN),stage=_hash(F.RESULT),rows=saved))
    for r in saved:
        for k,v in r['comparisons'].items():
            f=v['physical']
            if f is None:continue
            print('TT580 shared action',r['id'],k,v['other'],v['carried'],f['first_separation'],
                  f['same_actual_incoming'],f['other']['legal'],f['carried']['legal'],
                  [f[g]['issued_window']['gain']for g in ('other','carried')],flush=True)


if __name__=='__main__':
    run()
