"""Audit actual signed control changes and outgoing direction on TT369's stock samples."""
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt369_rejected_proposals as probe
from .tt4_transfer_trial import _hash, _read, _write


def report():
    p=probe.seal();d=_read(probe.ROOT/'results.json'); archive=_read(probe.STOCK)
    if d['protocol']!=_hash(probe.PLAN) or not d['complete']:
        raise ValueError('The original attempts are incomplete')
    comparison={r['shot']['id']:r for r in archive['rows']}; rows=[]
    for v,c in zip(d['rows'],p['cases'],strict=True):
        tape=Path(v['tape']); assert _hash(tape)==v['tape_sha256']
        r=_read(tape)['rows'][0];before=comparison[v['id']];after=r['tt369'];proposal=after['override']['rejected']
        if proposal and proposal not in after['batches']:
            raise ValueError('The issued candidate did not appear in the actual stock sample')
        for field,item in (('actual',r),('original',before)):
            if probe.incumbent.exact.info(item,v['leg'])!=v[field]:
                raise ValueError('Changed tape or target receipt')
        touches=[e for e in r['events'] if e['kind']=='contact' and e.get('side')==1 and e['step']>=c['far_strike_control']]
        contact=touches[0] if touches else None
        sep=next((e for e in r['events'] if contact and e['time']>=contact['time'] and e['kind']=='separation' and
                  e.get('collider')=='learner_racket'),None)
        start=after['override']['tick']; a,b=[np.asarray(q['actions'],dtype=np.float64) for q in (before,r)]
        n=min(len(a),len(b)); diff=np.max(np.abs(a[start:n]-b[start:n]),axis=1)
        changes=diff>1e-9; control_changed=int(changes.sum())
        counts=Counter('long' if x['long'] else 'early_or_short' for x in after['batches'] if x['contact'])
        rows.append(dict(id=v['id'],leg=v['leg'],prefix_controls_fixed=start,native_score=v['score'],
                         checked_original_candidates=len(after['batches']), early_contact_votes=dict(counts),
                         any_simulated_positive_contact=sum(x['contact'] and x['outgoing_y']>.32 for x in after['batches']),
                         distinct_stock_proposals=len({x['goals_sha256'] for x in after['batches']}),
                         watched_exact_candidate=proposal['goals_sha256'] if proposal else None,
                         override_proposed=bool(proposal),actual_changed_issued_controls=control_changed,
                         max_command_delta=float(diff.max()) if len(diff) else 0.,
                         changed_before_contact=int(changes[:contact['step']-start].sum()) if contact else None,
                         actual_contact_frame=contact,actual_separation_frame=sep,
                         actual_fault=r['events'][-1].get('reason'), actual_powered_answer=v['actual']['answered'],
                         claimed_false_negative=bool(not v['original']['paid'] and v['actual']['answered']),cpu_s=r['runtime_cpu_s']))
    result=dict(protocol_sha256=_hash(probe.PLAN),native_outcome_sha256=_hash(probe.ROOT/'results.json'),rows=rows)
    _write(probe.ROOT/'diagnostics.json',result)
    return result


if __name__=='__main__':report()
