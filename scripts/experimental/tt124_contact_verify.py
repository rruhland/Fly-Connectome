"""Replay actual TT124 commands in the unmodified native court, without an actor."""

from pathlib import Path

import numpy as np

from . import tt124_contact_curriculum as tt
from .tt37_opponent_audit import contact_observer, guarded, verify_clearance
from .tt40_long_low import same_trace

OUT = tt.ROOT / 'replay.json'
digest = tt.school.digest_json


def verify():
    plan = tt.checked()
    fork = tt._read(tt.OUT)
    if not fork['complete'] or fork['protocol'] != tt._hash(tt.PLAN):
        raise ValueError('Expected completed plan and issued tape receipt')
    evidence, docs = [], {}
    for item in fork['rows']:
        case = item['case']
        selected = {k: r['physical'] for k, r in item['arms'].items() if (r['physical'] or {}).get('landed')}
        if not selected:
            continue
        source = case['source']
        if source not in docs:
            docs[source] = tt.fork.earlier.source(Path(source))
        doc = docs[source]
        c, r = doc['cards'][case['i']], doc['rows'][case['i']]
        with tt.mpc.centered(np.asarray(doc['ready'])):
            a = tt.mpc.arena(width=64, height=48)
            cad = tt.mpc.arena(width=64, height=48, detail='cad')
            clear = tt.school.CourtClearance(cad.model, articulated=True)
            try:
                arms = {}
                for key, p in dict(stock=item['stock'], **selected).items():
                    blade = a.model.geom('learner_racket').id
                    if a.model.geom_size[blade, 0] != .076 or cad.model.geom_size[cad.model.geom('learner_racket').id, 0] != .076:
                        raise ValueError('Proof requires original geometry')
                    a.launch(r['shot'], card=c)
                    a.partner.reset(seed=c['seed'])
                    guarded(a, clear)
                    contacts = []
                    controls = r['actions'][:case['tick']] + p['controls']
                    previous = float(a.data.time)
                    with contact_observer(a, contacts):
                        for u in controls:
                            a.exchange(np.asarray(u), tt.mpc.FAR_COMMAND)
                            if not a.data.time > previous:
                                raise ValueError('Noncontinuous regulation tape')
                            previous = float(a.data.time)
                    verify_clearance(a)
                    clearance = a.clearance_result()
                    placements = a.point_placements()
                    delivered = placements['delivered'][case['leg']]
                    reference = r['placements']['delivered'][case['leg']]
                    legal_answer = any(e['kind'] == 'legal_return' and e['side'] == -1 for e in a.events
                                       if e['time'] > (delivered.get('near_contact') or {}).get('time', float('inf')))
                    if digest(a.events) != p['event_sha256'] or digest(delivered) != digest(p['delivered']):
                        raise ValueError(f'Changed regulation events after reissuing {key}')
                    if not all(same_trace(delivered[k], reference[k]) for k in ('far_contact', 'near_bounce')):
                        raise ValueError('Independent opponent sent a different received ball')
                    if key != 'stock' and not legal_answer:
                        raise ValueError('No real TT37 legal reply followed this repair')
                    if clearance['penetration_samples']:
                        raise ValueError('Actual command replay penetrated original CAD')
                    if not all(x['target'] == list(tt.draw(c, j, 'random', None)[0])
                               for j, x in enumerate(placements['requested'])):
                        raise ValueError('An opponent goal was not the standard continuous draw')
                    arms[key] = dict(controls=len(controls), control_sha256=digest(controls), events_sha256=digest(a.events),
                                     contacts=len(contacts), landed=delivered['near_landed'], answered=legal_answer,
                                     identical_delivery=True, clearance=clearance)
                evidence.append(dict(id=case['id'], leg=case['leg'], arms=arms))
            finally:
                a.close()
                cad.close()
    tt._write(OUT, dict(source_sha256=tt._hash(tt.OUT), replays=evidence))
    print(evidence, flush=True)


if __name__ == '__main__':
    verify()
