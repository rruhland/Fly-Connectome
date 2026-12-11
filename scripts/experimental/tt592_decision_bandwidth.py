"""Count how much genuinely observed post-opening experience the learner ignored."""
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

from . import tt592_live_continuation as T
from .tt4_transfer_trial import _read,_write,_hash
from .tt_rally_credit import rally_outcomes

SCALE=np.asarray([1.,1.,1.,.85,1.,.9,.68,.63])
OUT=T.ROOT/'decision-bandwidth.json'


def distance(a,b):
    return float(np.sqrt(np.mean(np.square((np.asarray(a)-b)/SCALE))))


def close(x,l,arm,paid):
    d=[distance(x,r['public'])for r in l if r['arm']==arm and r['legal']==paid]
    return min(d)if d else None


def later(q):
    count=q['opening_count']
    offers=0;paid=0
    for r in rally_outcomes(q['events']):
        if count>0:
            offers+=1;paid+=int(r['legal'])
        count+=r['legal']
    return offers,paid


def analyze(role):
    b=_read(T.BANK)
    mem=[];rows=[]
    for i in range(T.N):
        z=_read(T.output('live',i,role))
        if not z['complete']:raise ValueError('Wait for enrolled course settlement')
        if role=='reset':mem=[]
        a=dict(i=i,late_balls=0,late_earned=0,points_with_late=0,points_with_ignored_late=0,actually_updated=0,
               ordinary_points=len(z['points']),observations=[])
        for q in z['points']:
            n,s=later(q)
            a['late_balls']+=n;a['late_earned']+=s;a['points_with_late']+=n>0
            v=q['settled']
            if n and v is None:a['points_with_ignored_late']+=1
            if v is None:continue
            new,_=T.B.Memory(b,mem).choose(np.asarray(v['public']),False,0.)
            base,official=T.B.Memory(b).choose(np.asarray(v['public']),False,0.)
            if new!=v['choice']['exploit']:raise ValueError('Unreconstructed active contextual choice')
            v=dict(v,expected_exploit_memory=new,expected_exploit_archive=base,logical_override=new!=base,
                live_paid_dist=close(v['public'],mem,new,True),live_failed_dist=close(v['public'],mem,new,False),
                archive_paid_dist=close(v['public'],b['prior'],new,True),archive_failed_dist=close(v['public'],b['prior'],new,False),
                live_zero_paid_dist=close(v['public'],mem,'zero',True),live_zero_failed_dist=close(v['public'],mem,'zero',False),
                neutral_archive_support=official['support']['zero'])
            a['observations'].append(v);a['actually_updated']+=1
            mem.append(dict(q['settled'],stream=i))
        rows.append(a)
    return rows


def summary(rows):
    v=[x for a in rows for x in a['observations']]
    nk=('late_balls','late_earned','points_with_late','points_with_ignored_late','actually_updated','ordinary_points')
    d={k:sum(r[k]for r in rows)for k in nk}
    exploit=[a for a in v if not a['choice']['explore']]
    near={}
    for tag in ('archive','live','live_zero'):
        for status in ('paid','failed'):
            f=f'{tag}_{status}_dist'
            x=[a[f]for a in exploit if a[f]is not None]
            near[f]=dict(available=len(x),within_half_normalized_unit=sum(a<=.51 for a in x),median=median(x)if x else None)
    d.update(visit_fraction=d['actually_updated']/max(1,d['late_balls']),
        missed_late_opportunities=d['late_balls']-d['actually_updated'], late_faults=d['late_balls']-d['late_earned'],
        explore_count=sum(a['choice']['explore']for a in v),non_exploration=len(exploit),
        no_explore_overrides=sum(a['logical_override']for a in exploit),
        all_cue_overrides=sum(a['logical_override']for a in v),
        action=dict(Counter(q['arm']for q in v)),
        observed_effect=sum(a['optical_quality'] is not None for a in v),
        actual_post_decision_awards=sum(a['legal']for a in v),vicarious_nearest_exploit=near)
    return d


def run():
    a=[analyze(k)for k in ('carry','reset')]
    z=dict(protocol=_hash(T.PLAN),
       note='Potential later decisions count every real public opponent delivery after any previous official arm reward, including carried wins. The available visual phase at every missed opportunity was not logged, so this is a physical availability denominator. Nearest paid/failed distance is RMS in the exact pre-action normalized state metric. “Within” uses 0.51, the kernel bandwidth, and is diagnostic, not a gate.',
       by={k:dict(all=summary(v),closing=summary(v[-T.LAST:]),rows=v)for k,v in zip(('carry','reset'),a,strict=True)})
    _write(OUT,z)
    for k,v in z['by'].items():
        print(k,'all',v['all'],'closing',v['closing'])
    return z


if __name__=='__main__':run()
