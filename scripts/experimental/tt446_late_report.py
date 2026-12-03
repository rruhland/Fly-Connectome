"""Audit whether late refresh gives real legal and powered game improvement."""
from collections import Counter

import numpy as np

from . import tt446_late_footprint as t
from . import tt435_effect_report as pairing
from .tt4_transfer_trial import _hash,_read,_write


def acquisition(s,p):
    source=_read(t.BRANCH)
    if source['protocol']!=_hash(t.PLAN) or s['effect_tape']!=_hash(t.BRANCH):raise ValueError('Changed physical acquisition')
    counts=Counter();dif=[];gain=set();lost=set();summary={}
    for u,d in zip(p['training'],source['rows'],strict=True):
        if u['id']!=d['id']:raise ValueError('Wrong selected exact release')
        for q in d['phases']:
            phase=q['phase'];z=summary.setdefault(str(phase),Counter());pre=q['control']
            for a,b in q['pairs']:
                rs=[a,b]
                if not all(r['receipt_sha256']==pre['receipt_sha256'] for r in rs):raise ValueError('Not one actual physical input')
                for x in rs:
                    z.update(dict(official_branches=1,paid=x['paid'],answered=x['answered'],bounded=x['stop']=='censored',
                                  measurable_footprint=x['footprint'] is not None,
                                  measurable_outgoing=x['exit'][0] is not None,changed_signed_clock=any(
                                      max(map(abs,v['increment']))>.10 for v in x['issued'])))
                    if x['stop']!='censored':
                        if not pre['paid'] and x['answered']:gain.add((u['id'],u['leg']))
                        if pre['answered'] and not x['answered']:lost.add((u['id'],u['leg']))
                y=t.difference(a,b)
                for j,k in enumerate(('horizontal_mm','vertical_mm','outgoing_z_m','relative_exit_s','forward_progress_m','pay','answer')):
                    if y[j] is not None:z[k+'_paired']+=1
                dif.append(dict(id=u['id'],leg=u['leg'],phase=phase,observed_pairs=y,base=pre['paid'],base_power=pre['answered']))
    return dict(phase_by_total={k:dict(v) for k,v in summary.items()},previously_unpaid_to_newly_powered=sorted(gain),
                previously_powered_lost_by_some_exploration=sorted(lost),observed_signed_outcomes=dif,
                physical_acquisition_cpu_s=sum(u['cpu_s'] for u in source['rows']))


def export_public(p):
    """Publish measured motor experience without native referee-audit or true geometry fields."""
    z=_read(t.BRANCH)
    keys=('axis','sign','paid','answered','stop','footprint','exit','controls','issued','empirical_action')
    def public(r):return {k:r[k] for k in keys}
    rows=[]
    for case,s in zip(p['training'],z['rows'],strict=True):
        phases=[]
        for q in s['phases']:
            j=q['phase'];seen=case['phases'][j]
            phases.append(dict(phase=j,cue={k:seen[k] for k in ('tick','x','q','reference','key')},
                               control=public(q['control']),pairs=[[public(a),public(b)] for a,b in q['pairs']]))
        rows.append(dict(source_id=case['id'],source_receive=case['leg'],phases=phases))
    out=t.ROOT/'public-contrasts.json.gz'
    _write(out,dict(schema='tt446-public-camera-encoder-action-effect-v1',source=_hash(t.BRANCH),
                    depth_m=list(t.DEPTH),physical_axis_order=t.AXES.tolist(),rows=rows))
    return _hash(out)


def physical_sign_validation(m):
    """Cross-release check of actual new contrasts; never used to pick a held policy."""
    q={}
    for ph in (0,1):
        n=[x for x in m['nominal'] if x['phase']==ph]
        p=[r for r in m['differences'] if r['phase']==ph]
        v=t.Phase(n,p);stats={}
        for j,k in enumerate(('foot_x','foot_z','out_z','visible_time','partial_m','legal','powered')):
            labels=[]
            for i,r in enumerate(p):
                if not np.isfinite(v.d[i,j]):continue
                w=np.exp(-.62*np.mean((v.t-v.t[i])**2,axis=1))
                f=(v.g!=r['id'])&np.isfinite(v.d[:,j]);x=v.a[f];y=v.d[f,j];w=w[f]
                if not len(w):continue
                for g in set(v.g[f]):
                    same=v.g[f]==g;w[same]/=max(1.,w[same].sum()/1.4)
                coeff=np.linalg.solve(x.T@(w[:,None]*x)+.065*np.eye(3),x.T@(w*y))
                labels.append([float(v.a[i]@coeff),float(v.d[i,j])])
            d=np.asarray(labels)
            if not len(labels):continue
            cutoff=(.001,.001,.004,.003,.018,.10,.10)[j]
            signs=abs(d[:,1])>cutoff
            stats[k]=dict(observed=len(labels),nontrivial=int(sum(signs)),
                          sign_matches=int(sum(np.sign(d[signs,0])==np.sign(d[signs,1]))),
                          median_absolute_error=float(np.median(abs(d[:,0]-d[:,1]))),
                          zero_effect_median_absolute_error=float(np.median(abs(d[:,1]))))
        q[str(ph)]=stats
    return q


def profile(row):
    c=Counter();p=row['placements'];e=row['events'];o={a['leg']:a for a in p['delivered']}
    native=t.MP.audit(e,opening_side=1)
    if len(o)!=row['far'] or row['own']!=native['learner'] or len(o)!=native['opponent'] or e[-1]['kind']!='point':
        raise ValueError('Not a complete native regulation point')
    for j,r in enumerate(p['requested']):
        level=r['leg']
        nxt=p['requested'][j+1]['time_s'] if j+1<len(p['requested']) else float('inf')
        actual=o.get(level)
        if actual is None:
            feed=any(v['kind']=='legal_return' and v['side']==1 and r['time_s']<=v['time']<nxt for v in e)
            c['eligible_far_fail' if feed else 'no_feed']+=1;continue
        paid=bool(actual['near_landed'])
        c.update(dict(delivered=1,paid=paid,powered=paid and level+1 in o,
                      touched_fault=not paid and actual['near_contact'] is not None,
                      untouched=actual['near_contact'] is None,opened=level==0,opening_paid=level==0 and paid))
    return c


def evaluator():
    p=t.seal();m=_read(t.MODEL);s=acquisition(m,p)
    result=dict(protocol=_hash(t.PLAN),trained=_hash(t.MODEL),public_bank=export_public(p),acquisition=s,
                paired_held_release_prediction=physical_sign_validation(m))
    if m['held_open']:
        f=t.ROOT/'held-physical.json.gz';x=_read(f)
        if x['model']!=_hash(t.MODEL) or x['protocol']!=_hash(t.PLAN) or [z['id'] for z in x['rows']]!=[z['id'] for z in p['held']['assessment']]:
            raise ValueError('No omitted natural held point')
        paired={}
        for k in ('base','learned'):
            rr=[dict(id=r['id'],**r[k]) for r in x['rows']];cnt=Counter()
            for r in rr:cnt.update(profile(r))
            paired[k]=rr
            v=[r['own'] for r in rr];far=[r['far'] for r in rr]
            result[k]=dict(own=v,far=far,median=float(np.median(v)),zeros=v.count(0),five=sum(m>=5 for m in v),ten=sum(m>=10 for m in v),
                           **dict(cnt),actual_native_s=sum(r['seconds'] for r in rr))
        actual=pairing.pair(paired['base'],paired['learned']);u=Counter();detail=[]
        for r in x['rows']:
            native=r['learned'];o={q['leg']:q for q in native['placements']['delivered']};e=native['events'];pts={}
            for q in r['decisions']:
                t0=q['tick']*t.MP.DT
                i=sum(x['kind']=='legal_return' and x['side']==1 and x['time']<=t0 for x in e)-1
                if i not in o:continue
                pts.setdefault(i,{})[q['phase']]=q
            for i,phase in pts.items():
                p0,p1=phase.get(0),phase.get(1)
                has=any(np.linalg.norm(q['amplitude'])>.025 for q in phase.values())
                both=p0 is not None and p1 is not None
                changed=bool(both and np.linalg.norm(np.asarray(p1['amplitude'])-p0['amplitude'])>.025)
                u.update(dict(actual_receipt_with_decision=1,nonzero_proposal=has,two_late_measurements=both,
                              meaningful_refresh=changed,actual_paid_after_updated_refresh=changed and o[i]['near_landed'],
                              actual_power_after_updated_refresh=changed and o[i]['near_landed'] and i+1 in o,
                              actual_leg_after_refresh=changed and i>0))
                if has:detail.append(dict(id=r['id'],leg=i,refresh=changed,paid=o[i]['near_landed'],
                                          powered=o[i]['near_landed'] and i+1 in o))
            u['changed_signed_clocks']+=len(r['actual_corrections'])
        result.update(exact=actual,decision_counts=dict(u),actual_activated_receipts=detail,tape=_hash(f),
                      real_held_paired_cpu_s=sum(q['physical_cpu_s'] for q in x['rows']))
        print('TT446 fresh',result['base'],result['learned'],actual['score_delta'],actual['actual_exact'],dict(u),flush=True)
    _write(t.ROOT/'results.json',result);return result


if __name__=='__main__':evaluator()
