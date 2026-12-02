"""Independently replay the TT248 causal lease comparison and repeat RGB grading."""

from unittest.mock import patch

import numpy as np

from . import tt248_rebound_lease as trial
from . import tt37_joint_report as proof
from .tt4_transfer_trial import _hash, _read, _write


def compare():
    root = trial.ROOT
    tested = root / 'held-tail.json.gz'
    current, stock = _read(tested), _read(trial.STOCK)
    plan = _read(trial.PLAN)
    if current['cards'] != plan['assessment'] or len(current['rows']) != len(plan['assessment']):
        raise ValueError('Need complete same-native-offer comparison')
    optics = _read(root / 'observed.json.gz')
    former = {v['id']: v for v in optics['evidence']}
    witness = []
    with patch.object(proof, 'arena', trial.benchmark.GAME_PROFILE['full']):
        for c, treated in zip(current['cards'], current['rows'], strict=True):
            baseline = stock['rows'][stock['cards'].index(c)]
            digest = lambda r: r['tt243']['event_sha256']
            for mode, r in (('stock', baseline), ('continuity', treated)):
                res = proof.replay_case(current['ready'], 'random', c, r)
                if res['event_sha256'] != digest(r) or res['launches'] != 1:
                    raise ValueError('Independent continuation replay diverged')
                witness.append(dict(mode=mode, **res))
                print('replay', mode, c['id'], res['own'], res['clearance'], flush=True)
    assess = []
    for c, r in zip(current['cards'], current['rows'], strict=True):
        prior = former[c['id']]
        after = trial.optic_receipt(trial.benchmark.GAME_PROFILE['full'], current['ready'], c, r, 0)
        a, b = prior['signed_observed'], after['signed_observed']
        signed = None if not a or not b else dict(
            estimated_outgoing_change_mps=(np.asarray(b['outgoing']) - a['outgoing']).tolist(),
            estimated_radial_change_m=b['observed_radial_m'] - a['observed_radial_m'],
            estimated_forward_impulse_change_mps=b['observed_forward_impulse_mps'] - a['observed_forward_impulse_mps'])
        assess.append(dict(id=c['id'], inspected=after, optical_change=signed))
    result = dict(protocol_sha256=_hash(trial.PLAN), stock_tape_sha256=_hash(trial.STOCK),
                  treated_tape_sha256=_hash(tested), witness=witness, motion_echo=assess)
    _write(root / 'independent-proof.json.gz', result)


if __name__ == '__main__':
    compare()
