import sys
from types import SimpleNamespace

import numpy as np

sys.setrecursionlimit(max(sys.getrecursionlimit(), 5000))

from scripts.experimental import tt1990_wrist_feed as acquisition
from scripts.experimental import tt1991_wrist_rebound as fit
from scripts.experimental import tt1992_rebound_transfer as transfer


def camera():
    nominal = acquisition.target.audit.survey(acquisition._read(acquisition.ROOT / 'survey.json'))
    lens = acquisition.M.J.E.Registration(acquisition.target.calibrate()['checkpoint'])
    return acquisition.M.H.Calibrated(nominal, lens)


def test_table_packets_recreate_wrist_cue_and_prior():
    lens = camera()
    manifest = acquisition._read(acquisition.ROOT / 'manifest.json')
    source = fit._read(fit.ROOT / 'ungraded.json')
    assert source['manifest'] == acquisition._hash(acquisition.ROOT / 'manifest.json')
    for entry, evidence in zip(manifest['packets'], source['rows'], strict=True):
        path = acquisition.ROOT / entry['file']
        assert entry['sha256'] == acquisition._hash(path)
        packet = acquisition._read(path)['public']
        eye = acquisition.departure.View()
        for tick, sample in enumerate(packet['history']):
            point = acquisition.point(lens.at(sample['q']), sample['pixels'])
            action = eye.step(tick, point if acquisition.plausible(point) else None, packet['stride'])
            assert action.tolist() == sample['u']
        assert eye.cue == packet['cue'] and eye.reopen == packet['reopen']
        assert fit.estimate(packet, lens, 'shared') == evidence['fits']['shared']
    assert 'referee' not in source['rows'][0]
    e, _ = transfer.response()
    assert .89 < e < .96


def test_transfer_reconstructs_every_public_wrist_command():
    summary = transfer._read(transfer.ROOT / 'summary.json')
    nominal = transfer.F.audit.survey(transfer._read(transfer.F.ROOT / 'survey.json'))
    lens = transfer.F.calibrate()['checkpoint']
    prior, source = transfer.response()
    assert summary['fit'] == source and summary['rebound'] == prior
    assert len(summary['rows']) == len(transfer.T.JOBS)
    for row in summary['rows']:
        path = transfer.ROOT / f"{row['profile']}-wrist.json.gz"
        assert row['tape'] == transfer._hash(path)
        tape = transfer._read(path)
        actor = transfer.T.player(nominal, np.array(tape['limits']), lens, 'motor')
        actor.bounce.e = prior
        assert actor.bounce.trials == 0
        actor.begin('bounce')
        for (obs, q, ref, p), expected in zip(tape['history'], tape['trial']['actions'], strict=True):
            sight = None if obs is None else SimpleNamespace(center=np.array(obs[:2]), radius=obs[2])
            sampled = actor.command(sight, np.array(q), np.array(ref), obs)
            assert sampled.tolist() == expected and actor.history[-1][-1] == p
        assert actor.bounce.state() == tape['state']
