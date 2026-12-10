"""Read-only audit of TT540 action authority and matched native outcomes."""
from collections import Counter
from statistics import median
from . import tt540_innovation_actor as e
from .tt4_transfer_trial import _read,_write
from .tt_rally_credit import rally_outcomes


def run():
    p=e.check()
    m=_read(e.MODEL)
    r=_read(e.ROOT/'results.json')
    roles=('stock','learned','blind')
    assert all(r['metrics'][k]['n']==len(p['assessment_indices']) for k in roles)
    sources=[_read(e.path('practice',i)) for i in p['practice_indices']]
    used_train={row['card']['id'] for q in sources for row in q['points']}
    windows=[t for q in sources for row in q['points'] for t in row['windows']]
    training=dict(complete_streams=len(sources),points=sum(len(q['points']) for q in sources),
                  all_window_labels=dict(Counter(w['settlement'] for w in windows)),
                  randomized_actions=dict(Counter(str(w['a']) for w in windows if w['sampled'])),
                  played_legal=sum(q['returns'] for q in sources),
                  arm_won_on_return=sum(z['won_on_return'] for q in sources for row in q['points']
                                        for z in rally_outcomes(row['events'])),
                  absent_feeds=sum(row['reason']=='no_playable_feed' for q in sources for row in q['points']))
    probes=[]
    for a in e.OPTIONS.tolist():
        b=[w for w in windows if w['sampled'] and w['settlement']=='observed' and w['a']==a]
        probes.append(dict(action=a,n=len(b),mechanically_active=sum(w['actual_changed']>0 for w in b),
            actual_first=sum(w['current']['legal'] for w in b),
            following_delivered=sum(w['next'] is not None for w in b),
            actual_followup=sum(bool(w['next'] and w['next']['legal']) for w in b),
            paid_without_far_answer=sum(w['current']['won_on_return'] for w in b)))
    compare={}
    for rname in ('learned','blind'):
        cases=[]
        observed_optics={k:0 for k in ('stock','candidate')}
        for i,old in zip(p['assessment_indices'],r['rows'],strict=True):
            a,b=[_read(e.path(k,i)) for k in ('stock',rname)]
            assert a['complete'] and b['complete']
            assert not used_train.intersection(q['card']['id'] for z in (a,b) for q in z['points'])
            x,y=[z['points'][0] for z in (a,b)]
            n=next((j for j,(u,v) in enumerate(zip(x['actions'],y['actions'])) if u!=v),None)
            obs=old['roles']
            first_match=obs['stock']['first_fingerprint']==obs[rname]['first_fingerprint']
            if not first_match:raise ValueError('The independent native first input did not match')
            max_receive=lambda i:max((w['peak'] for w in y['windows'] if w['leg']==i),default=0.)
            cases.append(dict(id=old['id'],paired_scores=[a['returns'],b['returns']],played_first=[obs[k]['opening'] for k in
                ('stock',rname)],paid_followup=[obs[k]['second'] for k in ('stock',rname)],
                first_issued_divergence=n,
                agreed_first_input=first_match,
                changed_candidate_clock=obs[rname]['moved'],
                first_correction_peak=max_receive(0),followup_correction_peak=max_receive(1)))
            for k,z in (('stock',a),('candidate',b)):
                observed_optics[k]+=sum(q['captures'].get('rendered_1',0) for q in z['points'])
        compare[rname]=dict(rows=cases, odd_exposures=observed_optics,
            shortened=sum(d['paired_scores'][1]<d['paired_scores'][0] for d in cases),
            lengthened=sum(d['paired_scores'][1]>d['paired_scores'][0] for d in cases),
            matched_new_openings=sum(d['played_first']==[False,True] for d in cases),
            matched_lost_openings=sum(d['played_first']==[True,False] for d in cases),
            median_first_correction_peak=median(q['first_correction_peak'] for q in cases),
            material_correction_clocks=sum(d['changed_candidate_clock'] for d in cases))
    phase_counts=dict(fit_rewards=len(m['data']),stock_paid_anchors=m['paid_anchor'],blind_same_release_rotations=m['same_release_after_blind_rotation'])
    work=sum(q['cpu_s'] for z in sources for q in z['points'])
    work+=sum(q['cpu_s'] for i in p['assessment_indices'] for k in roles
             for q in _read(e.path(k,i))['points'])
    work+=sum(_read(e.path('retention-'+k,i))['cpu_s'] for i in range(len(p['retention'])) for k in ('stock','learned'))
    out=dict(training=training,training_signed_pay=probes,compare=compare,optimizer_counts=phase_counts,native_cpu_s=work)
    _write(e.ROOT/'outcome-audit.json',e.C.servo.util.normalize(out))
    print({k: {a:b for a,b in v.items() if a!='rows'} for k,v in compare.items()},training,round(work,2))


if __name__=='__main__':run()
