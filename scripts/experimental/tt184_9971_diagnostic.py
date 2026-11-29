"""Freeze the exact historical 9971 miss and unrelated ordinary continuation rescue."""
import argparse
from pathlib import Path

import numpy as np

from . import tt184_basin_play as pilot
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt49_cumulative_memory import load_rows
from .tt116_validate_memory import read_bank
from .tt119_short_experience import bank_model
from .tt125_first_three import previous_states

TAPES=pilot.setup.ROOT/'9971-receive-tapes.json.gz'
OUT=pilot.setup.ROOT/'9971-attribution.json'
REPLAY=pilot.setup.ROOT/'9971-exact-audit.json'


def origin():
    q=_read(pilot.OUT if pilot.OUT.exists() else pilot.INTERRUPTED)
    c=next(c for c in q['cases'] if c['spec']['release']==9971)
    spec=c['spec'];r=c['modes'][0]
    ready,card,old=pilot.setup.case_read(spec)
    return spec,r,ready,card,old


def history(spec,row):
    parent=Path(spec['source'])
    rows=_read(parent)['rows'][72:84]
    start,stop=[parent.with_name(f'live-{n}.json.gz') for n in (72,84)]
    last=load_rows(stop)
    start_weights=start.with_suffix('').with_suffix('.npz')
    with np.load(start_weights) as w:
        serial=int(w['serial'])
        first=read_bank(w)
    seq=previous_states(first,last,rows,serial)
    index=spec['game']-72
    before=next(bank for j,bank in enumerate(seq) if j==index)
    actual=bank_model(before,serial+index)
    additions=[entry for entry in last if entry[2][:2]==('live',serial+index+1)]
    actual.priors.online.extend(additions)
    got=actual.priors.digest()
    if got!=row['memory']['after'] or len(additions)!=row['planner']['credited_fragments']:
        raise ValueError('Did not reconstruct active receive motor bank at seven earned returns')
    earned={str(score):sum(v[2][-1]==score for v in additions) for score in range(1,spec['leg']+1)}
    if sum(earned.values())!=len(additions):
        raise ValueError('An after-cut historical bank write changed the starting motor source')
    return dict(point_start=row['memory']['before'],point_at_cut=got,earlier_earned_windows_by_paid_return=earned,
                sources={str(s):_hash(s) for s in (start_weights,stop,stop.with_suffix('').with_suffix('.npz'))})


def inspect():
    spec,v,ready,card,old=origin()
    k=spec['leg'];z=pilot.setup.target_offer(old,k)
    t=next(i for i,(a,b) in enumerate(zip(v['actions'],old['actions'])) if a!=b)
    earlier=[s for s in old['searches'] if s['tick']<t]
    now=next(s for s in old['searches'] if s['tick']==t)
    prior=earlier[-1]
    if t!=v['cut_tick'] or z['near_landed'] or not v['actual_answer']:
        raise ValueError('Not the observed distinct answered ordinary motion')
    for f in ('far_contact','near_bounce'):
        if digest_json(z[f])!=digest_json(v['offer'][f]):
            raise ValueError('Changed actual incoming native events')
    cut=z['near_bounce']['step']
    shared=[e for e in old['events'] if e['step']<=t]
    if digest_json(shared)!=v['prefix_sha256']:
        raise ValueError('Different common native prefix')
    miss=next(e for e in old['events'] if e['kind']=='separation' and e['collider']=='learner_racket'
                  and e['time']>=z['near_contact']['time'])
    _write(TAPES,dict(ready=ready,card=card,shot=old['shot'],leg=k,shared_native_prefix=v['prefix_sha256'],
                    shared_actions=digest_json(old['actions'][:t]),shared_ticks=t,
                    original=dict(actions=old['actions'],referee=old['score'],events=old['events'],
                                  offer=z,departure=miss,terminal=old['events'][-1]),
                    ordinary_continuation=dict(actions=v['actions'],referee=v['score'],events=v['events'],
                                  offer=v['offer'],departure=v['departure'],actual_answer=v['actual_answer'],
                                  hit_geometry=v['hit_geometry'],clearance=v['clearance'])))
    info=dict(release=9971,leg=k,exact_archival_source=_hash(Path(spec['source'])),tapes_sha256=_hash(TAPES),
              historical_history=history(spec,old),
              continuation_fixed_motor_memory=_read(pilot.POST)['rows'][-1]['memory']['after'],
              continuation_bank_source=str(pilot.POST),
              first_different_action_tick=t,old_legal_incoming_bounce_step=cut,earlier_searches=len(earlier),
              previous_historical_search=prior,first_differing_historical_search=now,
              historical_prepare_lease_ticks=3,stale_commitment_expired_before_replan=prior['tick']+3<=t,
              historical_warm_root_still_eligible=t-prior['tick']<pilot.mpc.HORIZON-1,
              causal_bounce_admission_at_first_different_command=not prior['bounced'] and now['bounced'],
              early_issued_history='All archived joint commands were issued through the matched native bounce. The fresh '
                    'receiver still observed the original RGB and own encoder tape chronologically from launch and '
                    'updated optical history and seven temporal samples, but did not execute any prior motor searches.',
              differing_state='Archived live TT111 bank with seven new legally earned lessons versus fixed TT152 bank. '
                    'Archived candidate RNG had advanced across prior searches. The continuation still had its initial '
                    'search RNG and no warm candidate. Stock can still give an expired preparation a warm-root candidate slot '
                    'within 20 ticks, even when none of its commands can still be applied directly. There can also be '
                    'a rounding difference between own actual actuator reference and '
                    'archived accumulated reference. Which part suffices is not established by these tapes.',
              reset_conclusion='The original actor already searched at the first differing command, on exactly its '
                    'ordinary five-tick cadence. It had no remaining prior three-tick preparation lease, so optical '
                    'clearing or re-arming of a stale lease alone does not explain this pair. Public bounce admission did occur '
                    'at t736, so a different causal test could remove only the old warm root, preserving all other state '
                    'and measuring sampling reallocation. This contrast has not been run.',
              contrast='No credit to paid-corridor tracking. This is a paired diagnostic, not a projected game gain.')
    _write(OUT,info)
    print(info['historical_history'],flush=True)
    print('same bounce',cut,'first changed rate',t,'historical prev/current',
          prior['tick'],now['tick'],'earlier searches',len(earlier),flush=True)


def verify():
    f=_read(TAPES)
    res={};w=f['leg']+1
    with pilot.setup.enabled(),pilot.mpc.centered(f['ready']):
        a=pilot.mpc.arena(width=64,height=48)
        try:
            guard=pilot.GripClearance(a.model,stock=True)
            for mode in ('original','ordinary_continuation'):
                v=f[mode]
                a.launch(f['shot'],card=f['card'])
                a.partner.reset(seed=f['card']['seed'])
                for t,u in enumerate(v['actions']):
                    if t==f['shared_ticks']:pilot.guarded(a,guard)
                    a.exchange(u,pilot.mpc.FAR_COMMAND)
                if digest_json(a.events)!=digest_json(v['events']):
                    raise ValueError('Saved match failed independent non-policy physical replay')
                if a.clearance_result()['penetration_samples']:
                    raise ValueError('Physical contact comparison includes CAD penetration')
                q=a.point_placements()['delivered']
                answered=len(q)>w and q[w]['near_bounce'] is not None
                if answered!=(mode=='ordinary_continuation'):
                    raise ValueError('Actual next powered partner answer does not verify')
                res[mode]=dict(verified=True,answered=answered,clearance=a.clearance_result(),
                     legal_own=pilot.audit(a.events,opening_side=1)['learner'],
                     contact=q[w-1]['near_contact'],next_far_legal=q[w]['near_bounce'] if answered else None,
                     departure=v['departure'],terminal=v['events'][-1])
        finally:a.close()
    _write(REPLAY,dict(tapes_sha256=_hash(TAPES),modes=res))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('inspect','verify'))
    {'inspect':inspect,'verify':verify}[p.parse_args().stage]()
