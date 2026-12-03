"""Independently grade the native consecutive-return optimization bouts."""
from collections import Counter

from . import tt432_multireturn_feedback as t
from .tt4_transfer_trial import _hash,_read,_write


def run():
    p=t.enroll();c=_read(t.BEST);pin=_hash(t.PLAN)
    zero=t.ROOT/'starting-controls.json.gz'
    if c['protocol']!=pin or c['controls_sha256']!=_hash(zero) or not c['completed']:
        raise ValueError('The fixed optimization must finish with its original controls')
    raw=_read(zero)['rows'];original={r['id']:r for r in raw}
    bas=list(original.values());state={};counts=Counter()
    def rows(v,scope):
        for r in v:
            score=t.MP.audit(r['events'],opening_side=1)
            if score['learner']!=r['own'] or score['opponent']!=r['far']:
                raise ValueError('Stored phase score is not the referee score')
            if r['stop']=='five_and_powered' and not (r['own']==5 and r['power']==5 and r['far']==6 and r['point'] is None):
                raise ValueError('A capped bout did not reach its genuine fifth answered own return')
            if r['stop']=='point' and r['point'] is None:
                raise ValueError('A default or cap was called a native point')
            counts[scope+'_rollouts']+=1;counts[scope+'_cpu_s']+=r['cpu_s']
            counts[scope+'_actual_clocks']+=r['ticks']
            counts[scope+'_near_paid']+=r['own'];counts[scope+'_far_paid']+=r['far'];counts[scope+'_powered_answers']+=r['power']
            counts[scope+'_point']+=r['stop']=='point';counts[scope+'_five_answered']+=r['stop']=='five_and_powered'
            counts[scope+'_censored']+=r['stop']=='censored';counts[scope+'_material_authority']+=r['max_rate_change']>.1
            counts[scope+'_eligible_far_failed']+=r['far_failed'].get('eligible',0)
    rows(bas,'reference')
    for v in c['history']:
        g=v['generation'];f=t.ROOT/f'generation-{g}.json.gz';d=_read(f)
        cohort=p['practice_batches'][g-1];a=[x['id'] for x in cohort]
        if d['measured_batch']!=a or d['protocol']!=pin or _hash(f)!=v['evidence_sha256']:
            raise ValueError('Changed ratified native population batch')
        if len(d['trials'])!=8 or any([r['id'] for r in m]!=a for m in d['trials']):
            raise ValueError('Population rollout assignment changed')
        original_batch=[original[id] for id in a]
        for member in d['trials']:
            rows(member,'population')
            if any(v['exact_opening']!=w['exact_opening'] for v,w in zip(member,original_batch,strict=True)):
                raise ValueError('The paired native entrants did not get the same opening')
        rows(d['validation'],'validation')
        if [r['id'] for r in d['validation']]!=[r['id'] for r in p['validation']]:
            raise ValueError('Different fixed validation assignments')
        champ=d['trials'][d['elite'][0]]
        state[str(g)]=dict(archival_original=t.aggregate(original_batch),best_sampled=t.aggregate(champ),
                           actual_validation=t.aggregate(d['validation']),used_same_launch=a,promoted=d['promoted'],
                           train_delta=[r['own']-s['own'] for r,s in zip(champ,original_batch,strict=True)],
                           measured_wall_s=d['wall_s'])
    out=dict(counts=dict(counts),generations=state,selected=c['selected_generation'],protocol=pin,
             kept_original_full_validation=c['entrance'],selected_validation=c['chosen_validation'])
    _write(t.ROOT/'audited-course.json',out);return out


if __name__=='__main__':run()
