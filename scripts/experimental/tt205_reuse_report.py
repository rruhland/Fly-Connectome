"""Separate actual action changes, weighted labels, and archived movement provenance."""
import argparse
from ast import literal_eval
from pathlib import Path

import numpy as np

from . import tt205_reuse_cause as study
from .tt4_transfer_trial import _hash, _read, _write
from .tt49_cumulative_memory import load_rows
from .tt125_first_three import previous_states


def mismatch(x,y):
    return next((i for i,(u,v) in enumerate(zip(x,y)) if u!=v),None if len(x)==len(y) else min(len(x),len(y)))


def original_banks(indices):
    f=study.source.course.ROOT/'live-12.json.gz'
    original=_read(study.ORD)
    with np.load(study.physical.weights(f)) as d:serial=int(d['serial'])
    rows=previous_states(load_rows(f),load_rows(study.ORD),original['rows'][12:],serial)
    return original,{j:[study.source.signature(x[1]) for x in bank]
                     for j,bank in enumerate(rows,12) if j in indices}


def root_at(notes,t,seen=()):
    """Find the accepted real trajectory ancestry, following warm roots backward."""
    row=next((r for r in reversed(notes) if r['tick']<=t and
              (r['selected'] is not None or r.get('prepared_index') is not None)),None)
    if row is None or row['tick'] in seen:return None
    chosen=row['selected'] if row['selected'] is not None else row['prepared_index']
    q=row['candidates'][chosen]
    route=[dict(kind=q['kind'],hash=q['sha256'],tick=row['tick'])]
    while 'parent' in q:
        q=row['candidates'][q['parent']]
        route.append(dict(kind=q['kind'],hash=q['sha256'],tick=row['tick']))
    if q['kind']=='warm':
        p=root_at(notes,q['previous_choice_tick'],seen+(row['tick'],))
        if p:
            return dict(route=route+p['route'],root=p['root'])
    return dict(route=route,root=q.get('prior'))


def causes(branch,before=None):
    s=branch['slates']
    if before is not None:s=[r for r in s if r['tick']<before]
    seen=sorted({k['record'] for r in s for k in r['weighted_records'] if k['record'] is not None})
    return dict(queries=len(s),changed_orders=[r['tick'] for r in s if r['admitted_indices']!=r['base_indices']],
                weighted_record_ids=seen,admitted_outside_baseline=[
                    r['tick'] for r in s if any(j>=r['limit'] for j in r['admitted_indices'])])


def summarize():
    plan=study.seal()
    info=_read(study.OUT)
    if not info.get('complete') or info['plan']!=_hash(study.PLAN):raise ValueError('Need both actual verified opening controls')
    I={r['spec']['index'] for r in info['records']}
    ordinary,origins=original_banks(I)
    start=np.load(study.physical.weights(study.CARRY))
    try:serial=int(start['serial'])
    finally:start.close()
    transformed=[]
    for d in info['records']:
        sp=d['spec'];i=sp['index'];full=d['full'];disable=d['blocked'];stock=ordinary['rows'][i]
        f=full['placements']['delivered'][0]['near_contact']
        t=mismatch(full['issued'],disable['issued'])
        o=mismatch(full['issued'],stock['actions'])
        c=causes(full,None if f is None else f['step'])
        labelmap={r['record']:r for r in d['labels']}
        receipt=root_at(full['searches'],o)
        if receipt and receipt['root']:
            k=receipt['root']
            k['motion_present_in_starting_ordinary_bank']=k['sha256'] in origins[i]
            for w in k['matches']:
                tag=literal_eval(w['tag'])
                w.pop('population',None)
                j=tag[1]-serial if tag[0]=='live' else -1
                if tag[0]=='live' and 1<=j<=i:
                    w.update(learned_at_practice_slot=j,learned_at_release=ordinary['cards'][j-1]['id'],
                             earned_on_own_return=tag[2])
        moved=next((r for r in full['slates'] if r['tick']==t),None)
        first_nominal=None if moved is None else dict(full=moved,
            blocked=next((s for s in disable['slates'] if s['tick']==t),None),
            full_ancestry=root_at(full['searches'],t),blocked_ancestry=root_at(disable['searches'],t))
        transformed.append(dict(release=sp['card']['id'],slot=i+1,physical_receipt_exact=sp['original_matched_receive_sha256'],
             modes={name:dict(legal=b['own_result'],actual_answer=bool(b['actual_answer']),cad=b['clearance'],
                      actions=len(b['issued']),bank=b['motor_bank']) for name,b in [('full',full),('blocked',disable)]},
             archived_ordinary_legal=stock['placements']['delivered'][0]['near_landed'],
             first_different_issued_vs_ordinary=o,first_different_issued_by_mask=t,
             full_vs_mask_equal_native=full['native_events']==disable['native_events'],
             full_vs_mask_equal_rng_trace=full['rng']==disable['rng'],
             through_original_first_contact=c,through_answer=causes(full),
             labels_actually_weighted_through_contact=[labelmap[q] for q in c['weighted_record_ids']],
             selected_motion_at_original_ordinary_divergence=receipt,first_changed_nominal=first_nominal))
    file=study.source.course.ROOT/'live-12.json.gz'
    r=dict(plan=_hash(study.PLAN),paired=_hash(study.OUT),
           attribution_source={str(x):_hash(x) for x in (file,study.physical.weights(file))},
           rows=transformed)
    _write(study.REPORT,r)
    for v in transformed:
        print(v['release'],'legal and answered',[(b['legal'],b['actual_answer']) for b in v['modes'].values()],
              'first changed',v['first_different_issued_by_mask'],
              'before contact',v['through_original_first_contact'],
              'root',v['selected_motion_at_original_ordinary_divergence'],flush=True)


if __name__=='__main__':
    summarize()
