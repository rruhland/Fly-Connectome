"""Read-only test for omitted achieved joint phase at ordinary stock search clocks."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import tt38_joint_mpc as mpc
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

SOURCE=Path('artifacts/tt340_middle_low_practice')
ROOT=Path('artifacts/tt380_phase_alias')
N=5
H=3
DECISION_Y=-1.05
RATE_GAP=.75  # rad/s RMS, 37.5 mrad equivalent displacement over the next 50 ms
QUERY_LIMIT=.90  # exact stock query norm, .225 RMS over its 16 coordinates
RIDGE=.015


def rows(doc, row, d, dt):
    own=np.array([clock/dt for side,clock in d['official_legal_scores'] if side==1]);iters=defaultdict(int)
    q=np.asarray([v[2][:N] for v in d['controls']]);u=np.asarray([v[3][:N] for v in d['controls']]);
    ref=np.asarray([v[4][:N] for v in d['controls']]); eyes=[v[1] for v in d['controls']]
    if (len(q)!=len(row['actions']) or d['release']!=row['shot']['id'] or
        d['physical_command_sha256']!=digest_json(row['actions']) or
        row['tt340_public']['sha256']!=_hash(Path(row['tt340_public']['path']))):
        raise ValueError('Original visible phase and actual command tape mismatch')
    outputs=[]
    for a in row['searches']:
        t=a['tick'];epoch=int(np.searchsorted(own,t+1e-8)); iters[epoch]+=1; eye=eyes[t]
        if eye is None or a['p']!=eye[:3] or not 2<=t<len(q)-H:raise ValueError('Stock phase was not saved at the measured causal clock')
        if not -1.62<eye[1]<-.49 or not eye[4]<-.9:raise ValueError('Unexpected actual stock search gate')
        d1=(q[t]-q[t-1])/dt;d0=(q[t-1]-q[t-2])/dt
        outputs.append(dict(id=d['release'],tick=t,epoch=epoch,ordinal=iters[epoch],stock_query=mpc.query(np.asarray(eye),q[t],ref[t]),
            rate=d1,rate_previous=d0,y=eye[1],u=u[t:t+H].ravel(),history=u[t-2:t].ravel(),
            delta=q[t+H]-q[t],one_clock=q[t+1]-q[t],legal_trials=a.get('legal_trials',0),chosen=a.get('chosen'),
            inbound_before_future_own_award=epoch<len(own)))
    return outputs


def qsum(values):
    a=np.array(values)
    return None if not len(a) else np.quantile(a,[.1,.5,.9]).tolist()


def support(train,test):
    result=[]
    for q in test:
        w=[x for x in train if x['id']!=q['id'] and x['inbound_before_future_own_award']]
        rank=np.asarray([np.linalg.norm(x['stock_query']-q['stock_query']) for x in w]); near=np.argsort(rank)[:7]
        sample=[]
        for j in near:
            p=w[j]; a=q['rate'];b=p['rate'];i=int(np.argmax(abs(a-b)))
            sample.append(dict(id=p['id'],tick=p['tick'],stock_distance=float(rank[j]),
                rate_gap_rms=float(np.linalg.norm(a-b)/np.sqrt(N)),large_opposed_largest_gap=bool(a[i]*b[i]<0 and abs(a[i])>.25 and abs(b[i])>.25),
                axis_largest_rate_difference=i,rates_rad_s=[float(a[i]),float(b[i])]))
        result.append(dict(id=q['id'],tick=q['tick'],ordinal=q['ordinal'],y=q['y'],legal_trials=q['legal_trials'],neighbors=sample))
    return result


def feature(r, add_rate):
    x=r['stock_query'];u=r['u']/.8;hist=r['history']/.8
    # Fair comparison also gives the old-state control the two actual previous signed commands.
    v=np.r_[x,hist,u,x[6:11]*x[11:16],x[11:16]*u[:N]]
    return np.r_[v,r['rate']/3.] if add_rate else v


def grouped_ridge(train,test):
    aa=[]
    for i in sorted({v['id'] for v in test}):
        a=[v for v in train if v['id']!=i];b=[v for v in test if v['id']==i]
        tags=np.array([v['id'] for v in a]);ys=np.asarray([np.r_[v['one_clock'],v['delta']] for v in a]);
        wanted=np.asarray([np.r_[v['one_clock'],v['delta']] for v in b]); p={}
        for phase,name in [(False,'query_prior_controls'),(True,'plus_encoder_rate')]:
            x=np.asarray([feature(v,phase) for v in a]);y=np.asarray([feature(v,phase) for v in b]);
            mu=x.mean(axis=0);sd=np.maximum(x.std(axis=0),.025)
            x=np.c_[np.ones(len(x)),(x-mu)/sd];y=np.c_[np.ones(len(y)),(y-mu)/sd]
            sx=np.array([1/(np.sum(tags==tag)*len(set(tags))) for tag in tags]); ridge=np.eye(x.shape[1])*RIDGE;ridge[0,0]=0.
            W=np.linalg.solve(x.T@(sx[:,None]*x)+ridge,x.T@(sx[:,None]*ys)); p[name]=y@W
        for j,v in enumerate(b):
            aa.append(dict(id=i,tick=v['tick'],ordinal=v['ordinal'],nominal_legal=v['legal_trials'],
                signed_rate_rms=float(np.linalg.norm(v['rate'])/np.sqrt(N)),
                rates_two_clocks_delta_rms=float(np.linalg.norm(v['rate']-v['rate_previous'])/np.sqrt(N)),
                commanded_displacement_rms=float(np.linalg.norm(v['delta'])/np.sqrt(N)),
                error_rms={k:[float(np.linalg.norm(e)/np.sqrt(N)) for e in np.split(w[j]-wanted[j],2)] for k,w in p.items()}))
    return aa


def summarize(detail, prediction):
    near=[(a,b) for a in detail for b in a['neighbors'] if b['stock_distance']<=QUERY_LIMIT];A=set((a['id'],a['tick']) for a,b in near)
    different=[(a,b) for a,b in near if b['rate_gap_rms']>=RATE_GAP and b['large_opposed_largest_gap']];B=set((a['id'],a['tick']) for a,b in different)
    donor=len({b['id'] for a,b in different}); stat={}
    for role in ('query_prior_controls','plus_encoder_rate'):
        for j,s in enumerate(('next_clock','next_three_clocks')):
            vals=np.array([a['error_rms'][role][j] for a in prediction]); stat[role+'/'+s]=qsum(vals)
    return dict(n=len(detail),releases=len({a['id'] for a in detail}),nearest_paid_stock_distance=qsum(
                [a['neighbors'][0]['stock_distance'] for a in detail]),n_close_paid_support=len(A),n_close_opposed=len(B),
                independent_donors_with_a_close_opposed_anchor=donor,
                causal_signed_rate_rms_rad_s=qsum([q['signed_rate_rms'] for q in prediction]),
                change_in_adjacent_estimated_rates_rms_rad_s=qsum([q['rates_two_clocks_delta_rms'] for q in prediction]),
                factual_displacement_rms_rad_next_three=qsum([q['commanded_displacement_rms'] for q in prediction]),
                errors_p10_p50_p90_rad=stat,
                close_and_opposed_receipts=[dict(id=a['id'],tick=a['tick'],neighbor=b) for a,b in different])


def main():
    ROOT.mkdir(exist_ok=True,parents=True); point=SOURCE/'ordinary-live.json.gz';doc=_read(point)
    keys=[Path(r['tt340_public']['path']) for r in doc['rows']]; S=ROOT/'protocol.json'
    p=dict(scope='Only the eight already measured TT340 ordinary course points. No new plant calls, no fit or evaluation on TT374. '
                 'Earlier TT347 studied endpoint tracking on these releases, not this exact stock query support.',
           synopsis='Prespecify the first or second actual stock search after the last own legal award and optical y > -1.05m. '
                    'Label actual legal trials only from stock search, donor pay from an imminent same-epoch public legal score. '
                    'A close contrasting potential donor is in the 7 closest paid searches from OTHER measured releases at '
                    'ordinary normalized stock distance <= .90, RMS achieved signed rate difference >= .75 rad/s and opposite '
                    'signs each > .25 rad/s in the largest-gap joint. Proximity of played public donor states is not archive lookup. '
                    'Test conditional three-clock factual displacement with fixed ridge (release-balanced, leave whole release out). '
                    'Both models get the actual first three issued commands for comparing dynamics, an offline possible-command '
                    'diagnostic rather than promising those commands in live play. Only one gets backward-differenced q rates. '
                    'Early and zero-nominal-legal strata are evaluation-only. No real proposal, official score, or result attribution.',
           pins={str(k):_hash(k) for k in [point,*keys,Path(__file__),Path(mpc.__file__)]},
           support_cutoff=QUERY_LIMIT,rate_gap_rad_s=RATE_GAP,ridge=RIDGE,early_y=DECISION_Y,horizon=H)
    if S.exists() and p!=_read(S):raise ValueError('Archive analysis plan changed')
    if not S.exists():_write(S,p)
    all_rows=[]
    for r,k in zip(doc['rows'],keys,strict=True):
        d=_read(k); all_rows+=rows(doc,r,d,d['control_dt'])
    predict=grouped_ridge(all_rows,all_rows);neighbors=support(all_rows,all_rows); partitions={}
    for name, m in [('all',lambda a:True),('first_two',lambda a: a['ordinal']<=2 and a['y']>DECISION_Y),
                    ('first_two_zero_stock_legal',lambda a:a['ordinal']<=2 and a['y']>DECISION_Y and not a['legal_trials'])]:
        n=[a for a in neighbors if m(a)]; wanted={(a['id'],a['tick']) for a in n}; q=[a for a in predict if (a['id'],a['tick']) in wanted]
        partitions[name]=summarize(n,q)
    out=dict(plan_sha256=_hash(S),partitions=partitions,per_search=neighbors,LOO_prediction=predict)
    _write(ROOT/'results.json',out)
    print({k:{a:b for a,b in v.items() if a!='close_and_opposed_receipts'} for k,v in partitions.items()})


if __name__=='__main__':main()
