"""Examine, but never teach from, native TT254 contacts and the closest legal-half miss."""
from unittest.mock import patch

import numpy as np

from . import tt254_consequence_strike as t


def contact(row):
    hit = next((e for e in row['events'] if e['kind']=='contact' and e['side']==1),None)
    if hit is None:
        return None
    departure = next(e for e in row['events'] if e['kind']=='separation' and e.get('collider')=='learner_racket')
    bounce = next((e for e in row['events'] if e['kind']=='bounce' and e['time']>departure['time']),None)
    initial = row['strike']['controls'][0]['tick']
    actions = np.asarray(row['actions'][initial:hit['step']])[:,:5]
    # Sum the ordered minimum normalized motor travel, independent of any idle ticks.
    travel = float(np.sum(np.max(abs(actions),axis=1))/.8)
    return dict(touch_tick=hit['time']/t.DT,near_contact_xyz=hit['location'],initial_tick=initial,
                ideal_ordered_motion_ticks=travel,actual_incoming_mps=hit['incoming'],
                departure_mps=departure['velocity'],first_bounce_xyz=None if bounce is None else bounce['location'])


def finish():
    known=t._read(t.prior.NEIGHBORS)
    control={c['id']:r for c,r in zip(known['cards'],known['rows'],strict=True)}
    receipts={}
    for name in ('played','drive'):
        path=t.ROOT/(name+'.json.gz')
        d=t._read(path)
        rows=d['rows']
        since=1 if name=='played' else 0
        trials=rows[since:-1]
        moves={t.digest_json(r['actions']) for r in trials}
        outcomes=[contact(r) for r in trials]
        best=max((i for i,z in enumerate(outcomes) if z and z['first_bounce_xyz']),
                 key=lambda i:outcomes[i]['first_bounce_xyz'][1])+since
        q,r=d['cards'][best],rows[best]
        with t.fast.enabled(),patch.object(t.replay,'arena',t.bench.full.arena):
            proof=t.replay.replay_case(d['ready'],'random',q,r)
        if proof['event_sha256']!=t.digest_json(r['events']) or proof['clearance']['penetration_samples']:
            raise ValueError('Closest net approach did not independently reproduce safely')
        first=[t.check(r,control[c['id']]) for r,c in zip(rows,d['cards'],strict=True)]
        negative=rows[-1]
        old=control[t.NEGATIVE]
        if negative['actions']!=old['actions'] or negative['events']!=old['events']:
            raise ValueError('Low control changed')
        receipts[name]=dict(tape=t._hash(path),exact_original_incoming=all(first),
                            distinct_adapted_tapes=len(moves),adapted_attempts=len(trials),
                            total_cpu_s=sum(r['runtime_cpu_s'] for r in rows),
                            native_contacts=outcomes,closest_net_attempt=best,
                            low_negative_action_and_event_exact=True,closest_net_replay=proof)
    t._write(t.ROOT/'native-spatial-audit.json',receipts)
    print('TT254 native spatial audit',[(k,len(v['native_contacts']),v['closest_net_attempt'],
          v['closest_net_replay']['clearance']['samples']) for k,v in receipts.items()],flush=True)


if __name__=='__main__':
    finish()
