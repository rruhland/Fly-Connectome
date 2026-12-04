"""Paired uncertainty and actual fallback activation for the fixed TT469 cohort."""
from collections import Counter

import numpy as np

from . import tt469_defensive_reliability as study
from .tt4_transfer_trial import _hash, _read, _write


def paired_interval(rows,n=20000):
    rng=np.random.default_rng(study.SEED+78);tot=np.zeros((n,4),dtype=np.int64)
    for width in ('compact','lateral'):
        m=[r for r in rows if r['roles']['tt463']['exposure']==width]
        z=np.array([[r['roles'][u][k] for u in study.ROLES for k in ('answered','legal')] for r in m],dtype=np.int64)
        if len(z):tot+=z[rng.integers(len(z),size=(n,len(z)))].sum(axis=1)
    q=tot[(tot[:,1]>0)&(tot[:,3]>0)]
    if not len(q):return None
    return np.quantile(q[:,2]/q[:,3]-q[:,0]/q[:,1],[.025,.975]).tolist()


def audit():
    study.seal();d=study._read(study.TAPES);judge=study._read(study.ROOT/'results.json');
    if d['plan_sha256']!=_hash(study.PLAN) or judge['tape']!=_hash(study.TAPES):raise ValueError('Changed fixed cohort')
    result=Counter();st=[]
    for r in d['rows']:
        z=r['roles']['tt467'];e=z['point']['events'];p=z['point']['placements'];
        for a in z['interventions']:
            if a['mode']!=study.new.PROFILE:continue
            idx=a['leg'];d0=next((u for u in p['delivered'] if u['leg']==idx),None)
            strikes=[x for x in e if x['kind']=='contact' and x['side']==-1 and x['time']>=a['time']]
            l='accepted' if a['accepted'] else 'declined';result[l]+=1
            if a['accepted']:
                s=dict(id=r['id'],leg=idx,clock=a['time'],native_far_bounce=None if d0 is None else d0['near_bounce'],
                        actual_far_strike=None if not strikes else strikes[0],certified_geometry=a['support'])
                st.append(s);result['accepted_with_actual_far_strike']+=bool(strikes);result['accepted_with_legal_far_delivery']+=d0 is not None
    out=dict(plan=_hash(study.PLAN),tape=_hash(study.TAPES),paired_rate_difference_interval=paired_interval(d['rows']),
             mechanism=dict(result),accepted_native_outcomes=st)
    _write(study.ROOT/'paired-activation.json',out);print('TT469 activation',dict(result),'paired interval',out['paired_rate_difference_interval'],flush=True)


def commissioned_cert():
    """Check reach using the actually enacted separation, not the selected preview."""
    C=study.commissioning
    raw=_read(C.OUT);r=next(q for q in raw['rows'] if q['genuine_gain']);z=r['new'];proposal=next(q for q in r['defensive_attempts'] if q['accepted'])
    s=next(e for e in z['events'] if e['time']>=proposal['time'] and e.get('collider')=='rival_racket')
    chosen,_=C.check()
    with C.earlier.world(chosen[r['id']]) as (a,_):
        p=a.partner;path=p.flight.outgoing(*(s[k] for k in ('ball','velocity','spin')),-1.86)
        reach=p.atlas.screen(path,timing=True)
    out=dict(commissioning_sha256=_hash(C.OUT),release=r['id'],actual=r['new']['placements']['delivered'][-1],
             actual_separation=s,verified_timed_patch=reach,original_requested=proposal['target'])
    _write(study.ROOT/'commissioned-actual-reach.json',out);return out


if __name__=='__main__':
    from argparse import ArgumentParser
    c=ArgumentParser(description=__doc__);c.add_argument('--commissioned-cert',action='store_true');a=c.parse_args()
    (commissioned_cert if a.commissioned_cert else audit)()
