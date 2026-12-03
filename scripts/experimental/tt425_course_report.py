"""Verify motor-memory inheritance, assisted practice and both complete unassisted exams."""
from collections import Counter
from unittest.mock import patch

import numpy as np

from . import tt425_carried_history as run
from .tt4_transfer_trial import _hash, _read, _write


def grade():
    plan = run.assign()
    current = plan['start']
    course = []
    for stage in run.BLOCKS:
        credit = _read(run.ROOT/(stage+'-update.json'))
        tape_path = run.ROOT/(stage+'.json.gz')
        tape = _read(tape_path)
        if credit['before']!=current or credit['after']!=_hash(run.ROOT/(stage+'-readout.npz')) or credit['tape']!=_hash(tape_path):
            raise ValueError('Broken motor-memory chain')
        if tape['cards'] != plan['decks'][stage]['assessment'] or any(r['tt408']['entrance']!=current for r in tape['rows']):
            raise ValueError('Game did not use its carried motor checkpoint')
        counts=Counter()
        for row in tape['rows']:
            issued = np.asarray(row['actions'])
            invitations={x['prior_own']:x for x in row['tt408']['consideration']}
            seen={o['leg'] for o in row['placements']['delivered']}
            for o in row['placements']['delivered']:
                invitation=invitations.get(o['leg'])
                before_hit=o['near_contact']['time'] if o['near_contact'] else np.inf
                actual=invitation and invitation['invited'] and any(
                    z['owner']==invitation['clock'] and z['tick']*run.base.DT<before_hit
                    and np.max(np.abs(issued[z['tick']]-z['student']))>.002 for z in row['tt408']['sensor'])
                mode='assisted' if actual else 'pupil'
                counts[mode+'_offers']+=1
                if o['near_landed']:
                    counts[mode+'_legal']+=1
                    if o['leg']+1 in seen:
                        counts[mode+'_answered']+=1
        course.append(dict(stage=stage,**credit,ownership=dict(counts),
                           simulation_cpu_s=sum(r['runtime_cpu_s'] for r in tape['rows']),
                           simulated_s=sum(r['tt243']['native_game_s'] for r in tape['rows'])))
        current=credit['after']
    roles={}
    tapes={}
    for role,pathhash in [('entry',plan['start']),('trained',current)]:
        tape=tapes[role]=_read(run.ROOT/('assessment-'+role+'.json.gz'))
        if tape['cards']!=plan['decks']['assessment']['assessment'] or len(tape['rows'])!=len(tape['cards']):
            raise ValueError('Incomplete panel')
        for r in tape['rows']:
            if r['tt386']['policy_sha256']!=pathhash or r['planner'] or r['tt386']['candidate_rollouts'] or r['searches'] or r['tt386']['runtime_training_only_observer']:
                raise ValueError('Unexpected assessment controller')
        with patch.object(run.assay.center,'central_draw',run.assay.wider.wider.STOCK_DRAW):
            m = run.assay.wider.recovery.grading.metrics(tape)[0]
        roles[role]={k:m[k] for k in ('total','score','median','zero','maximum','at_least_five','at_least_ten','phase','terminal')}
        timings=[r['tt386']['decisions_after_camera_cpu_s'][1] for r in tape['rows'] if r['tt386']['decisions_after_camera_cpu_s'] is not None]
        roles[role]['median_point_p95_decision_ms']=1000*float(np.median(timings)) if timings else None
    pairs=[]
    for left,right in zip(tapes['entry']['rows'],tapes['trained']['rows'],strict=True):
        arr=[r['placements']['delivered'] for r in (left,right)]
        same=bool(all(arr) and run.assay.wider.recovery.arrival(left['events'],arr[0][0])==run.assay.wider.recovery.arrival(right['events'],arr[1][0]))
        pairs.append(dict(id=left['shot']['id'],scores=[r['score']['learner'] for r in (left,right)],exact_opening=same,
                          opening=[bool(o[0]['near_landed']) if o else None for o in arr]))
    _write(run.ROOT/'results.json',dict(course=course,roles=roles,pairs=pairs))
    print([(r,s['total'],s['median'],s['zero'],s['at_least_five'],s['maximum']) for r,s in roles.items()])


if __name__=='__main__':
    grade()
