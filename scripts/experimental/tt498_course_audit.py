"""Describe physically observed branch effects and exact incoming surfaces."""
from collections import Counter
import math

import numpy as np

from . import tt498_physical_course as f
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes


RESULT=f.ROOT/'native-paired-audit.json'


def matched_attempts(a,b):
    X=a['placements']['delivered'];Y=b['placements']['delivered'];A,B=map(lambda g:rally_outcomes(g['events']),(a,b));
    origin=f.P.raw.source.direct.lesson.prior.arrival
    different=next((j for j,(x,y) in enumerate(zip(a['actions'],b['actions'])) if x!=y),None)
    s=min(len(a['actions']),len(b['actions'])) if different is None else different
    out=[]
    for i,(x,y) in enumerate(zip(X,Y)):
        tx=x['far_contact']['time'];ty=y['far_contact']['time'];
        if tx!=ty or s<math.ceil(tx*60.-1.e-10) or origin(a['events'],x)!=origin(b['events'],y):break
        out.append(dict(leg=i+1,far_contact_s=tx,near_touched=[bool(d['near_contact']) for d in (x,y)],
                        own_legal=[A[i]['legal'],B[i]['legal']],far_answer=[A[i]['powered'],B[i]['powered']]))
    return different,out


def polarity():
    """Compare the task-relevant size of failure to the intervention it would judge."""
    d=_read(f.model.OUT);a=_read(f.model.DATA);old={(z['id'],z['stage']):z['control']['start']['tick'] for z in a['paired']};out={};
    for kind in f.model.METHODS:
        E=[];F=[]
        for r in d['groups']:
            if r['stage']!='observed':continue
            t=old[r['id'],r['stage']];base=r['rows'][0]
            def numbers(m,observed):
                if m is None:return None
                return np.r_[m['clock']-(t if observed else 0),m['radial'],m['plane_gap'],m['face_speed'],m['normal']]
            v0=numbers(base['actual_proxy'],True);p0=numbers(base['estimate'][kind]['proxy'],False)
            for x in r['rows']:
                v=numbers(x['actual_proxy'],True);p=numbers(x['estimate'][kind]['proxy'],False)
                if v is None or p is None:continue
                E.append(p-v)
                if x['option']>=0 and v0 is not None and p0 is not None:F.append([v-v0,p-p0]);
        E=np.asarray(E);P=np.asarray(F);true,pred=P[:,0],P[:,1];s=np.sqrt(np.mean((pred-true)**2,axis=0));z=np.sqrt(np.mean(true**2,axis=0));
        m=abs(true[:,1])>.012
        out[kind]=dict(fields=['clocks','radial_m','plane_gap_m','surface_vx','surface_vy','surface_vz','nx','ny','nz'],
            absolute_rms=np.sqrt(np.mean(E**2,axis=0)),absolute_n=len(E),paired_n=len(P),signed_estimate_rmse=s,
            paired_zero_estimate_rmse=z,material_radial=int(np.sum(m)),correct_radial=int(np.sum(np.sign(true[m,1])==np.sign(pred[m,1]))))
    return out


def readout():
    X=_read(f.AUDIT);D=_read(f.EXAM);S=_read(f.SCORE);vectors={};raw={};stage=Counter()
    for g in X['acquired']:
        r=g['control'];s=r['optics']['observed_velocity'];j=g['id']
        for a in g['options']:
            z=a['row'];u=z['optics']['observed_velocity'];v=tuple(z['setpoint']);I=vectors.setdefault(v,Counter());
            I.update(n=1,material=a['actual_motion']>.085,new_legal=not r['legal'] and z['legal'],new_powered=not r['legal'] and z['powered'],
                     lost_legal=r['legal'] and not z['legal'],aggregate_score_change=z['point_legal']-r['point_legal'])
            if s is not None and u is not None:
                delta=np.asarray(r['shared_frame'])@(np.asarray(u)-np.asarray(s));
                I.update(two_observed_departures=1,material_forward=abs(delta[1])>=.40,material_upward=abs(delta[2])>=.40)
                if abs(delta[2])>=.40:stage[(j,'upward')]+=1
                if abs(delta[1])>=.40:stage[(j,'forward')]+=1
    stages=f.seal()['stages'];B={r['key']:r['row']['record'] for r in D['rows']};R={};
    for role in S['roles']:
        if role=='raw':continue
        cases=[];C=Counter()
        for c in stages['exam']:
            i=c['id'];a,b=B[f'{i}/raw'],B[f'{i}/{role}'];x,y=rally_outcomes(a['events']),rally_outcomes(b['events']);k,s=matched_attempts(a,b)
            va,vb=sum(a['legal'] for a in x),sum(b['legal'] for b in y);
            cases.append(dict(id=i,scope=c['exposure'],same=s,first_distinct_issued_cmd=k,score=[va,vb],offers=[len(x),len(y)]));
            C.update(improved=vb>va,worsened=vb<va,tied=vb==va,matching_receives=len(s),matching_opening=bool(s),
                gained_exact=sum(not q['own_legal'][0] and q['own_legal'][1] for q in s),
                gained_exact_powered=sum(not q['own_legal'][0] and q['far_answer'][1] for q in s),
                lost_exact=sum(q['own_legal'][0] and not q['own_legal'][1] for q in s),
                first_gain=int(bool(s and s[0]['own_legal']==[False,True])),first_lost=int(bool(s and s[0]['own_legal']==[True,False])));
        R[role]=dict(cases=cases,summary=C)
    Z=f.model.strike.normalize(dict(protocol=_hash(f.DECK),native=_hash(f.EXAM),archived_contact_proxy=polarity(),
           new_physical_choices=[dict(option=list(k),**w) for k,w in vectors.items()],
           new_measurable_signed_direction={m:len({i for i,k in stage if k==m}) for m in ('forward','upward')}, exam=R));
    _write(RESULT,Z);return Z


if __name__=='__main__':
    p=readout();print(p['new_physical_choices'],p['new_measurable_signed_direction'],{k:v['summary'] for k,v in p['exam'].items()})
