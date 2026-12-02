"""Recheck the TT265 intervention tapes and compare real departures, not contact count."""

from unittest.mock import patch

import numpy as np

from . import tt265_wing_preparation as trial, tt37_joint_report as witness
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write


def outcome(row):
    tail = row['placements']['delivered'][-1]
    touch = tail['near_contact']
    depart = (next((e for e in row['events'] if e.get('collider')=='learner_racket'
                   and e['time']>=touch['time']),None) if touch else None)
    lo, hi = tail['far_contact']['time'], (touch or row['events'][-1])['time']
    nominal = [r for r in row['searches'] if lo<r['tick']/60<=hi]
    faults = [e['reason'] for e in row['events'] if e['kind'] == 'point']
    return dict(legal=bool(tail['near_landed']), touch=touch,
                departure_mps=depart['velocity'] if depart else None,
                receiver_searches=len(nominal),
                best_nominal_center_separation_m=min((r['best_separation_m'] for r in nominal),default=None),
                final_nominal_center_separation_m=(nominal[-1]['best_separation_m'] if nominal else None),
                terminal=faults[-1] if faults else None)


def verify():
    stock = _read(trial.ENTRY)
    pilot = trial.ROOT/'practice.json.gz'
    doc = _read(pilot)
    rows = []
    with patch.object(witness,'arena',trial.original.opponent.arena):
        for c, r in zip(doc['cards'],doc['rows'],strict=True):
            before = stock['rows'][stock['cards'].index(c)]
            exact = [trial.physical_signature(v['placements']['delivered'][-1]) for v in (before,r)]
            if len(set(exact)) != 1:
                raise ValueError('Terminal wing received a different actual opponent impact or bounce')
            independently = witness.replay_case(doc['ready'],'random',c,r)
            if independently['event_sha256'] != digest_json(r['events']) or independently['launches'] != 1:
                raise ValueError('Complete native action replay diverged')
            if independently['clearance']['penetration_samples']:
                raise ValueError('Correction requires body interference')
            comparison = [outcome(x) for x in (before,r)]
            delta = None
            if all(v['departure_mps'] for v in comparison):
                delta = (np.asarray(comparison[1]['departure_mps'])-comparison[0]['departure_mps']).tolist()
            rows.append(dict(card=c, exact_native_incoming=exact[0], old_new=comparison, departure_delta_mps=delta,
                             replay=independently))
            print(c['id'], comparison[0]['terminal'], comparison[1]['terminal'], delta,
                  independently['clearance']['penetration_samples'],flush=True)
    _write(trial.ROOT/'native-proof.json',dict(practice_sha256=_hash(pilot), baseline_sha256=_hash(trial.ENTRY),
                                             rows=rows))


if __name__ == '__main__':
    verify()
