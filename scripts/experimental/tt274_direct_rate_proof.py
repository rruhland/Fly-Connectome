"""Check real issued authority and independently replay representative TT274 fates."""

from unittest.mock import patch

import numpy as np

from . import tt274_direct_rate_search as trial, tt37_joint_report as witness
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write


def run():
    comparison = _read(trial.ROOT/'results.json')
    all_rows = []
    replay = []
    source = comparison['practice']
    for s in source:
        doc = _read(trial.Path(s['control_file']))
        c,r = doc['cards'][0],doc['rows'][0]
        for q in r['tt274']['issued']:
            np.testing.assert_allclose(r['actions'][q['tick']], q['actual'],rtol=0.,atol=1.e-10)
            if max(abs(x) for x in q['delta'])<=trial.EPS:
                raise ValueError('Logged intervention had no real issued authority')
        active = [e['delta'] for e in r['tt274']['issued']]
        e = r['tt274']['gate']
        all_rows.append(dict(label=s['label'],same_physical_ball=bool(s['same_ball']), actual_changed_ticks=len(active),
                             rms_change=float(np.sqrt(np.mean(np.asarray(active)**2))) if active else 0.,
                             maximum_changed_rate=float(np.max(np.abs(active))) if active else 0.,
                             target_phase=e and e['tick'], touch=s['touch'],paid=s['paid'],
                             native_outgoing=s['outgoing_native_diagnostic'], camera_support=s['echo'] is not None,
                             physical_tape_sha256=_hash(trial.Path(s['control_file']))))
        if s['label'] not in ('zero','scout-01','scout-02','scout-03'):
            continue
        with patch.object(witness,'arena',trial.base.opponent.arena):
            res = witness.replay_case(doc['ready'],'random',c,r)
        if res['event_sha256']!=digest_json(r['events']) or res['launches']!=1:
            raise ValueError('Direct rate authority physical tape failed to replay')
        replay.append(dict(label=s['label'], **res))
        print(s['label'], 'CAD', res['clearance'],flush=True)
    output = dict(authority=all_rows, replay=replay,
                  mechanism='Every nonzero candidate diverts the ongoing stock rate by a fixed positive blend. '
                            'A small coefficient does not make output approach the unmodified stock trace. '
                            'This population sampled large behavior deviations around a successful forward touch; '
                            'none retained enough forward flight for the predeclared shaping readout.')
    _write(trial.ROOT/'physical-proof.json',output)


if __name__ == '__main__':
    run()
