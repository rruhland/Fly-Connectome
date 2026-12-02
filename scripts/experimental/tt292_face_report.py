"""Account for every physical TT292 offer, failure, and newly retained motor row."""

import argparse
from ast import literal_eval
from collections import Counter

import numpy as np

from . import tt292_face_curriculum as study
from .tt4_transfer_trial import _hash, _read, _write


def summary(row):
    c=Counter()
    p=row['placements']; actual={o['leg']:o for o in p['delivered']}; request=p['requested']
    entries=[]
    for i,r in enumerate(request):
        end=request[i+1]['time_s'] if i+1<len(request) else np.inf
        native=[a for a in row['events'] if r['time_s']<=a['time']<end]
        feed=any(e['kind']=='legal_return' and e.get('side')==1 for e in native)
        o=actual.get(i)
        capped=(i==len(request)-1 and row['score']['returns']>=study.CAP and
                row['tt243']['stop'] not in ('point','timeout','let'))
        label=('physical_offer' if o else 'unresolved_by_practice_cap' if capped else
               'eligible_far_did_not_deliver' if feed else 'no_legal_feed')
        c[label]+=1
        c['attempts']+=1
        checks=[x for y in row['tt243']['far_plan'] for x in y.get('portfolio_checks',[]) if y['leg']==i]
        c['candidate_searches']+=len(checks)
        c['candidate_failures']+=sum(not q['accepted'] for q in checks)
        c['candidate_nominal_window_empty']+=sum(q['windows']==0 for q in checks)
        if o:
            c['near_paid']+=bool(o['near_landed'])
            c['near_missed']+=not o['near_landed']
        entries.append(dict(leg=i,lesson=r['portfolio'][0].get('stratum','other'),label=label,selected=r['selected_index'],
                            prior_far_checks=checks,physical=bool(o),near_paid=bool(o and o['near_landed']),
                            near_touch=bool(o and o['near_contact'])))
    assert c['physical_offer']==row['score']['opponent']
    assert c['near_paid']==row['score']['learner']
    return dict(counts=c,entries=entries)


def weight_rows(f):
    with np.load(study.ordinary.weights(f)) as a:
        state,goal,tags=a['states'].copy(),a['goals'].copy(),a['tags'].copy()
        return int(a['serial']),[(x.tobytes(),y.tobytes(),str(z)) for x,y,z in zip(state,goal,tags,strict=True)]


def main():
    p=study.checked()
    res=_read(study.RESULTS)
    source=study.SOURCE
    serial,start=weight_rows(source)
    outset=set(start)
    stage_results=[]
    for v in res['stage']:
        name=v['name']; dest=study.ROOT/(name+'.json.gz'); d=_read(dest)
        current,rows=weight_rows(dest)
        assert d['carry_sha256']==_hash(source)
        assert d['checkpoint_sha256']==_hash(study.ordinary.weights(dest))
        known=set(start)
        new=[z for x,y,z in rows if (x,y,z) not in known]
        labels=Counter(literal_eval(z)[1] for z in new)
        for i,r in enumerate(d['rows'],start=serial+1):
            assert r['tt292']['credited_snippets']==labels[i]
        assert all(literal_eval(z)[0]=='live' and literal_eval(z)[2]==1 for z in new)
        assert current-serial==len(d['rows'])
        tab=[summary(r) for r in d['rows']]
        counts=Counter()
        for t in tab:
            counts.update(t['counts'])
        stage_results.append(dict(phase=name,all_clocks=[dict(id=c['id'],**r,**w['tt292'])
                                                        for c,r,w in zip(d['cards'],tab,d['rows'],strict=True)],
                                  whole_counts=counts,preserved_new=len(new),
                                  overall_new_rows_vs_entrance=sum(k not in outset for k in rows)))
        source=dest
        serial,start=current,rows
    x=_read(study.ROOT/'frozen-availability.json.gz')
    y=_read(study.ROOT/(study.STAGES[0]+'.json.gz'))
    pairs=study.paired(x,y)
    for r,a,b in zip(pairs,x['rows'],y['rows'],strict=True):
        r['first_changed_command']=next((j for j,(u,v) in enumerate(zip(a['actions'],b['actions'])) if u!=v),None)
    hold_pairs=[]
    if res['held']:
        a,b=[_read(study.ROOT/(k+'.json.gz')) for k in ('held-entrance','held-carried')]
        hold_pairs=study.paired(a,b)
        for r,x,y in zip(hold_pairs,a['rows'],b['rows'],strict=True):
            r.update(exact_commands=x['actions']==y['actions'],exact_events=x['events']==y['events'],
                     first_changed_command=next((j for j,(u,v) in enumerate(zip(x['actions'],y['actions'])) if u!=v),None))
    _write(study.ROOT/'credit-and-delivery-audit.json',dict(source_plan_sha256=_hash(study.PLAN),
        stages=stage_results,frozen_opening_pair=pairs,ordinary_frozen_holdout=hold_pairs,
        actual_novel_rows_retained=sum(k not in outset for k in start)))


if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
