"""Reissue only the actual prior failure label and its opposite-outcome placebo."""
import argparse
from time import process_time
import numpy as np

from . import tt205_reuse_cause as test
from .tt4_transfer_trial import _hash, _read, _write

OUT=test.ROOT/'single-lesson.json.gz'
TRAINING=test.ROOT/'true-training-replay.json'


def run():
    cfg,test_rows=test.seal(),_read(test.OUT)
    if test_rows['plan']!=_hash(test.PLAN) or not test_rows['complete']:
        raise ValueError('Require both original conditioned opening ablations')
    d=[r for r in test_rows['records'] if r['full']['own_result'] and not r['blocked']['own_result']]
    if len(d)!=1:
        raise ValueError('Exactly one necessary label case required for this narrow follow-up')
    pair=d[0]
    full=pair['full']
    before=full['placements']['delivered'][0]['near_contact']['step']
    ids={v['record'] for q in full['slates'] if q['tick']<before for v in q['weighted_records']
         if v['record'] is not None}
    if len(ids)!=1:
        raise ValueError('Not a singleton physically consumed label')
    j=next(iter(ids));note=next(v for v in pair['labels'] if v['record']==j)
    if note['paid']:
        raise ValueError('Observed label was an actual failure')
    spec=pair['spec']
    doc,restore=test.starting(cfg)
    old=restore[spec['index']]
    seen=doc['rows'][note['practice_slot']-1]
    start=process_time()
    out=dict(causal_source=_hash(test.OUT),plan=_hash(test.PLAN),spec=spec,record=note,
             true_training_point=dict(published_slot=note['practice_slot'],score=seen['score'],
                  issued=seen['actions'][note['issued_tick']],terminal=seen['events'][-1],
                  later_assigned_exposure=dict(points=spec['index']-note['practice_slot'],
                       own=sum(r['score']['learner'] for r in doc['rows'][note['practice_slot']:spec['index']]),
                       seconds=sum(r['events'][-1]['time'] for r in doc['rows'][note['practice_slot']:spec['index']]))),
             rows=[])
    if OUT.exists():
        c=_read(OUT)
        if c['causal_source']!=out['causal_source']:raise ValueError('Changed singleton audit')
        out=c
    with np.load(test.mpc.BANK) as z:raw=test.mpc.DeepField(z,'local')
    with test.physical.enabled(),test.mpc.centered(doc['ready']):
        a=test.mpc.arena();res=test.mpc.resources(a)
        try:
            for name,invert in [('actual_failure_only',()),('false_success_same_record',(j,))][len(out['rows']):]:
                b=test.play(a,res,raw,doc['ready'],spec,old,[j],invert=invert)
                b.update(name=name,exact_full_actions=b['issued']==full['issued'],
                         exact_full_native=test.digest_json(b['native_events'])==test.digest_json(full['native_events']),
                         exact_begin_candidate_rng=b['rng'][0]['rng_before']==full['rng'][0]['rng_before'])
                out['rows'].append(b)
                out['cpu_s']=process_time()-start
                _write(OUT,out)
                print(name,'paid',b['own_result'],'answered',bool(b['actual_answer']),
                      'exact full action tape',b['exact_full_actions'],flush=True)
        finally:res[0].close();a.close()


def verify_training():
    doc=_read(test.LIVE);proof=_read(OUT);note=proof['record']
    i=note['practice_slot']-1
    card=doc['cards'][i];r=doc['rows'][i]
    n=next(n for n in r['searches'] if n['tick']==note['issued_tick'])
    if n['chosen']!='credited' or n['reuse_outcome']!={k:note[k] for k in ('paid','query','motion')}:
        raise ValueError('The older failed record did not belong to an actually accepted reuse')
    with test.physical.enabled(cameras=False),test.mpc.centered(doc['ready']):
        a=test.mpc.arena(width=64,height=48)
        try:
            guard=test.physical.GripClearance(a.model,stock=True)
            a.launch(r['shot'],card=card);a.partner.reset(seed=card['seed'])
            test.physical.guarded(a,guard)
            for u in r['actions']:
                a.exchange(u,test.mpc.FAR_COMMAND)
            counted=test.physical.audit(a.events,opening_side=1)
            cad=a.clearance_result()
            if test.digest_json(a.events)!=test.digest_json(r['events']) or \
               test.digest_json(a.point_placements())!=test.digest_json(r['placements']) or cad['penetration_samples']:
                raise ValueError('The original failed reuse exposure failed independent real replay')
        finally:a.close()
    _write(TRAINING,dict(source=_hash(test.LIVE),causal_source=_hash(OUT),card=card,record=note,
            previously_issued_action=r['actions'][note['issued_tick']],physical_point_terminal=r['events'][-1],
            total_elapsed_s=r['events'][-1]['time'],score=counted,clearance=cad))
    print('Native training exposure',card['id'],counted['learner'],counted['opponent'],
          'terminal',r['events'][-1]['reason'],cad['samples'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',nargs='?',default='run',choices=('run','verify_training'))
    {'run':run,'verify_training':verify_training}[p.parse_args().stage]()
