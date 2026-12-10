"""Verify every positive-pulse repair and the paid loss on signed-only physical replay."""
from time import monotonic,process_time
import os

import numpy as np

from . import tt529_pulse_course as S
from . import tt462_streak_witness as witness
from .tt37_opponent_audit import guarded,verify_clearance,contact_observer
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes


def main():
    os.sched_setaffinity(0,{1});os.nice(max(0,6-os.getpriority(os.PRIO_PROCESS,0)))
    p=S.check();W={w['key']:w for w in _read(S.SOURCES)['rows']}
    previous=S.ROOT/'witness-progress.json'
    proofs=_read(previous)['rows'] if previous.exists() else []
    wall,cpu=monotonic(),process_time()
    with S.T.C.speed.fast_court(),witness.court(_read(S.T.C.NEAR.source.PLAN)['ready']) as(a,cad):
        for c in p['cases']:
            d=_read(S.ROOT/f"case-{c['index']:02d}.json.gz")
            z,b=[next(q for q in d['branches'] if q['amount']==v) for v in (0.,.024)]
            if bool(z['target']['legal'])==bool(b['target']['legal']):continue
            w=W[c['key']];cut=w['receipt'][c['leg']]['cut']['t']
            for r in (z,b):
                if any(row['id']==c['id'] and row['amount']==r['amount'] for row in proofs):continue
                controls=w['actions'][:cut]+[q['u'] for q in r['public']];contacts=[];start=process_time();early=False
                with S.T.C.NEAR.local.partner.enabled([]):
                    a.launch(w['shot'],card=w['card']);a.partner.reset(seed=w['card']['seed']);guarded(a,cad)
                    with contact_observer(a,contacts):
                        for i,u in enumerate(controls):
                            q=a.exchange(np.asarray(u),S.T.MP.FAR_COMMAND)
                            if (q[2] or q[3]) and i+1!=len(controls):
                                equal=0
                                for x,y in zip(a.events,r['events']):
                                    if digest_json(x)!=digest_json(y):break
                                    equal+=1
                                rr=rally_outcomes(a.events)
                                _write(S.ROOT/'witness-first-divergence.json',dict(id=c['id'],amount=r['amount'],
                                    actual_controls=i+1,recorded_controls=len(controls),actual_events=a.events,
                                    recorded_events=r['events'],actual_placements=a.point_placements(),
                                    exact_initial_events=equal,first_actual=a.events[equal:equal+1],
                                    first_recorded=r['events'][equal:equal+1],
                                    actual_target=rr[c['leg']] if len(rr)>c['leg'] else None,
                                    recorded_target=r['target'],no_steps_after_native_terminal=True))
                                if len(rr)<=c['leg'] or rr[c['leg']]!=r['target']:
                                    raise ValueError('Early native replay changes earned target label')
                                early=True
                                break
                    verify_clearance(a);clear=a.clearance_result()
                    exact_events=digest_json(a.events)==digest_json(r['events'])
                    exact_placements=digest_json(a.point_placements())==digest_json(r['placements'])
                    if not early and not(exact_events and exact_placements):
                        raise ValueError('Independent TT529 signed reissue changed physical outcome')
                    target=rally_outcomes(a.events)[c['leg']]
                    if target!=r['target']:raise ValueError('Actual reward label mismatch')
                proofs.append(dict(id=c['id'],leg=c['leg'],amount=r['amount'],target=target,controls=i+1,
                    source_sha256=_hash(S.ROOT/f"case-{c['index']:02d}.json.gz"),events_exact=exact_events,placements_exact=exact_placements,
                    target_label_exact=True,partial_suffix_divergence=early,
                    actual_events_if_diverged=list(a.events) if early else None,
                    actual_placements_if_diverged=a.point_placements() if early else None,
                    contacts=contacts,clearance=clear,clear=not clear['penetration_samples'],
                    no_near_actor_or_camera=True,cpu_s=process_time()-start))
                _write(S.ROOT/'witness-progress.json',dict(rows=proofs))
                print('TT529 witness',c['id'],r['amount'],target,'clear',proofs[-1]['clear'],flush=True)
    _write(S.ROOT/'signed-witness.json',dict(rows=proofs,cpu_s=process_time()-cpu,wall_s=monotonic()-wall,
        new_performance_draws=0,selected_verification_only=True))


if __name__=='__main__':main()
