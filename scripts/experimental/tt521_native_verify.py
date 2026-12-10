"""Signed-only independent physical/CAD replay; this acquires no new performance draws."""
from pathlib import Path
from time import monotonic, process_time
import os

import numpy as np

from . import tt521_transfer as transfer
from . import tt521_full_streaks as full
from . import tt462_streak_witness as witness
from .tt37_opponent_audit import guarded, verify_clearance, contact_observer
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes


def main():
    os.sched_setaffinity(0, {1})
    os.nice(max(0, 6-os.getpriority(os.PRIO_PROCESS, 0)))
    wall,cpu=monotonic(),process_time()
    result=transfer.report(transfer.check())
    corpus={r['key']:r for r in _read(transfer.T.C.CORPUS)['rows']}
    cases=[]
    for r in result['rows']:
        if 'roles' not in r:
            continue
        if not r['roles']['stock']['legal'] and r['roles']['shadow']['legal']:
            path=transfer.ROOT/f"case-{r['index']:02d}.json.gz"
            d=_read(path);w=corpus[r['key']];cut=w['receipt'][r['leg']]['cut']['t']
            for role in ('stock','shadow'):
                b=d['branches'][role]
                cases.append(dict(label=f"natural/{r['id']}/{role}",source=str(path),source_sha256=_hash(path),
                    card=w['card'],shot=w['shot'],actions=w['actions'][:cut]+[s['u'] for s in b['public']],
                    events=b['events'],placements=b['placements'],target_leg=r['leg'],expected=b['target']))
    # A full-game gain is verified only if the complete sealed assessment exists.
    # This is outcome-selected engineering verification, never a further held trial.
    if (full.ROOT/'results.json').exists():
        f=full.report(full.check())
        if f['complete']:
            positive=next((r for r in f['rows'] if r['roles']['shadow']['returns'] >
                           max(r['roles'][z]['returns'] for z in ('stock','coupled'))),None)
            negative=next((r for r in f['rows'] if r['roles']['shadow']['returns'] <
                           r['roles']['stock']['returns']),None)
            for kind,candidate in [('full_gain',positive),('full_regression',negative)]:
                if candidate is None:
                    continue
                for role in ('stock','shadow'):
                    path=full.ROOT/f"streak-{candidate['index']:02d}-{role}.json.gz"
                    for point in _read(path)['points']:
                        cases.append(dict(label=f"{kind}/{candidate['id']}/{role}/point{point['point_index']}",
                            source=str(path),source_sha256=_hash(path),card=point['card'],shot=point['shot'],
                            actions=point['actions'],events=point['events'],placements=point['placements'],
                            target_leg=None,expected=None,opening_count=point['opening_count'],
                            closing_count=point['closing_count'],reason=point['reason']))
    proofs=[]
    with transfer.T.C.speed.fast_court(), witness.court(_read(transfer.T.C.NEAR.source.PLAN)['ready']) as(a,cad):
        for c in cases:
            start=process_time();contacts=[]
            with transfer.T.C.NEAR.local.partner.enabled([]):
                a.launch(c['shot'],card=c['card']);a.partner.reset(seed=c['card']['seed']);guarded(a,cad)
                with contact_observer(a,contacts):
                    for i,u in enumerate(c['actions']):
                        z=a.exchange(np.asarray(u),transfer.T.MP.FAR_COMMAND)
                        if (z[2] or z[3]) and i+1!=len(c['actions']):
                            raise ValueError('Native replay stopped before saved action suffix')
                verify_clearance(a);clear=a.clearance_result()
                if any(digest_json(got)!=digest_json(c[key]) for key,got in
                       [('events',a.events),('placements',a.point_placements())]):
                    raise ValueError('Independent signed-only physical reissue diverged')
                target=None if c['target_leg'] is None else rally_outcomes(a.events)[c['target_leg']]
                if target!=c['expected']:
                    raise ValueError('Actual target label changed on independent reissue')
                independent_counter=None
                if c['target_leg'] is None:
                    stats=witness.native_stats(a.events)
                    independent_counter=witness.update_count(c['opening_count'],stats)
                    if (independent_counter['closing']!=c['closing_count'] or
                        independent_counter['reason']!=c['reason']):
                        raise ValueError('Independent full-point and carry counter disagrees')
            row=dict(label=c['label'],source=c['source'],source_sha256=c['source_sha256'],
                     controls=len(c['actions']),events_exact=True,placements_exact=True,
                     target=target,contacts=contacts,clearance=clear,clear=not clear['penetration_samples'],
                     no_near_actor_or_camera=True,independent_full_counter=independent_counter,
                     cpu_s=process_time()-start)
            proofs.append(row)
            _write(transfer.development.ROOT/'independent-replay-progress.json',dict(rows=proofs))
            print('TT521 independent',c['label'],row['controls'],target,'clear',row['clear'],flush=True)
    _write(transfer.development.ROOT/'independent-replay.json',dict(rows=proofs,
        cpu_s=process_time()-cpu,wall_s=monotonic()-wall,new_performance_draws=0,
        selected_verification_only=True,selection='All three natural-transfer repairs, both factual sides; '
        'plus first full16 shadow gain over both comparators and first stock regression, both factual streams. '
        'Whole points use independent native legal-count/carry verification.'))


if __name__=='__main__':
    main()
