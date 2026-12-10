"""Fixed +5-clock archive diagnostic: new feedback information versus late authority."""
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from . import tt573_expanded_course as E, tt579_effect_servo as S
from .tt4_transfer_trial import _hash, _read, _write

LATER = 5
MIN_PLAN_ROOM = 8


def measure(now, previous, cut):
    x=np.asarray(cut['x']);later=np.asarray(now['x']);q=np.asarray(now['q'])[:5]
    q0=np.asarray(cut['q'])[:5];last=np.asarray(previous['q'])[:5];ref=np.asarray(now['ref'])[:5]
    dt=LATER/60.
    model=x[:3]+dt*x[3:6]+np.array([0.,0.,-4.9*dt*dt])
    speed=x[3:6]+np.array([0.,0.,-9.8*dt])
    return np.clip(np.r_[(q-q0)/.18,(q-last)/.045,(ref-q)/.09,
                 (later[:3]-model)/[.040,.060,.057],(later[3:6]-speed)/[.7,.7,.8]],-4.,4.)


def extraction():
    cases=E.check()['practice'];out=[];missing=[]
    for c in cases:
        base=_read(E.dest(c,0));q=base['cut'];g=base['target'];t=q['t']+LATER
        if not (g and base['scorable']):
            missing.append([c['id'],'no_official_zero'])
            continue
        view={p['t']:p for p in base['public_suffix']}
        current=view.get(t);past=view.get(t-1)
        if current is None or past is None or current['x'] is None or current['x'][4]>=-.85:
            missing.append([c['id'],'missing_or_no_longer_inward_public_packet'])
            continue
        # Physical times are *audit of remaining opportunity only*, never features.
        physical=base['placements']['delivered'][c['leg']]
        contact=physical['near_contact']
        remaining=None if contact is None else float(contact['time']*60.-t)
        if remaining is not None and remaining<=0.:
            missing.append([c['id'],'native_verify_observation_not_before_contact'])
            continue
        l=measure(current,past,q);early=S.cue(q)
        z=base['actual_suffix'];same=[];all_delta=[]
        for k in range(1,len(S.T.NAMES)):
            a=_read(E.dest(c,k));b=a['target'];u=a['actual_suffix']
            if not (b and a['scorable']) or len(u)<=LATER:
                continue
            # Exact prefix and actual observed current public packet. Retain small but
            # nonzero prefix shifts only as a separate lower-quality proximity audit.
            upto=np.array(z[:LATER])-np.array(u[:LATER])
            all_delta.append(float(np.max(np.abs(upto))))
            stop=min(len(z),len(u),LATER+MIN_PLAN_ROOM)
            later=np.array(z[LATER:stop])-np.array(u[LATER:stop])
            if not len(later) or float(np.max(np.abs(later)))<.025 or np.any(upto!=0.):
                continue
            v=a['public_suffix'][LATER]
            if any(v[f]!=current[f]for f in ('t','x','q','ref')):
                raise ValueError('Identical signed late prefixes differ in the public frame')
            k_score=S.credit(S.paid(g),S.paid(b))
            same.append(dict(option=k,legal=b['legal'],powered=b['powered'],credit=k_score))
        out.append(dict(id=c['id'],group=c['lesson'],role=c['origin_role'],width=c['width'],
            fault=not g['legal'],tick=t,known_controls_to_contact=remaining,
            early=early.tolist(),late=np.r_[early,l].tolist(),
            exact_late_options=same,near_late_prefixes=sum(v<=.025 for v in all_delta),
            count_preexisting_options=len(all_delta)))
    return out,missing


def fit(rows,key):
    x=np.asarray([a[key]for a in rows]);y=np.asarray([a['fault']for a in rows],int)
    scored=[]
    for i in range(len(x)):
        take=np.arange(len(x))!=i
        # Same regularizer, no adaptive feature, window, or split choice. Public units
        # were fixed in advance and are shared in the two nested covariate sets.
        m=LogisticRegression(C=.30,solver='lbfgs',max_iter=400).fit(x[take],y[take])
        scored.append(float(m.predict_proba(x[i:i+1])[0,1]))
    return scored


def grade(rows,key):
    p=[a[key]for a in rows];y=[a['fault']for a in rows]
    k=int(np.ceil(len(rows)*.25))
    worst=sorted(rows,key=lambda r:r[key],reverse=True)[:k]
    return dict(n=len(rows),faults=sum(y),auc=float(roc_auc_score(y,p))if len(set(y))>1 else None,
        brier=float(brier_score_loss(y,p)),riskiest_quarter_n=len(worst),
        riskiest_quarter_faults=sum(a['fault']for a in worst),
        riskiest_quarter_paid=sum(not a['fault']for a in worst))


def report():
    fit_model=_read(S.FIT)
    if not fit_model['final'] or fit_model['source_protocol']!=_hash(E.PLAN):
        raise ValueError('Analysis requires the already frozen full cohort')
    rows,missing=extraction()
    a,b=fit(rows,'early'),fit(rows,'late')
    for n,q in enumerate(rows):
        q['early_risk']=a[n];q['later_risk']=b[n]
    cand=[a for a in rows if a['group']=='ordinary']
    touch=[a['known_controls_to_contact']for a in rows if a['known_controls_to_contact']is not None]
    timing=dict(known_contact=len(touch),unknown_no_contact=len(rows)-len(touch),
             known_contact_median_clock_room=float(np.median(touch)),
             known_contact_eight_or_more=sum(x>=MIN_PLAN_ROOM for x in touch))
    exact=[q for q in rows if q['exact_late_options']]
    act=dict(material_exact_same_prefix_branches=sum(len(a['exact_late_options'])for a in rows),
             unique_exact_late_roots=len(exact),
             exact_late_new_legal_roots=sum(q['fault']and any(v['legal']for v in q['exact_late_options'])for q in exact),
             exact_late_paid_loss_roots=sum(not q['fault']and any(not v['legal']for v in q['exact_late_options'])for q in exact),
             maximum_prefix_difference_at_most_point_025=sum(q['near_late_prefixes']for q in rows),
             alternative_exact_prefix_candidates=sum(q['count_preexisting_options']for q in rows))
    all_value={k:grade(rows,k)for k in ('early_risk','later_risk')}
    ordinary={k:grade(cand,k)for k in ('early_risk','later_risk')}
    out=dict(protocol=_hash(E.PLAN),prior_frozen_effect=_hash(S.FIT),clock_after_common_cue=LATER,
             whole_release_omitted=True,all=all_value,ordinary=ordinary,missed=missing,
             independent_native_room=timing,actual_matching_late_authority=act,rows=rows,
             scope='Read-only later public vulnerability prediction on the original actuator. The first five '
                   'actual controls are unchanged TT553. No native contact in the model. Later physical '
                   'motor authority is counted separately only where recorded controls and camera/body '
                   'really matched through the later observation. A predictive gain would not buy a '
                   'different executed stroke, and no outcomes fit the frozen TT579 model.')
    _write(S.ROOT/'late-cue-diagnostic.json',out)
    print('TT579 late cue',all_value,ordinary,timing,act,'missing',Counter(x[1]for x in missing),flush=True)


if __name__=='__main__':
    report()
