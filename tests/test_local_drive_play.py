import numpy as np

from scripts.continual import local_drive as model, local_drive_play as play
from scripts.continual import local_drive_play_score as score, signed_response_archive as archive
from scripts.continual import signed_response_state_score as split


def test_recompute_nominal_edits_from_the_two_latest_reads():
    practice, _, limits, pose, shift, _, _ = split.reverse_split()
    response, _, count = model.acquire(practice, limits)
    d = archive.read(play.ROOT/'trials.json.gz')
    assert count == d['intervals']
    assert set(d['training']).isdisjoint(r['id'] for r in d['rows'])
    for row in d['rows']:
        trial = row['trials'][0]
        q, u, ref = map(np.array, [trial['q'], trial['rate'], trial['ref']])
        assert (q[:, :2] == q[0, :2]).all() and abs(u).max() <= .8
        f = np.array(row['key'][:6])
        edit, pred, _ = play.intervention(response, pose, shift, limits, f, q[0, :2], ref, u[0])
        assert np.max(abs(edit)) <= .15
        np.testing.assert_allclose(pred, trial['predicted'], rtol=0., atol=1e-9)
        np.testing.assert_allclose(u[1]-u[0], edit, atol=1e-12)
        np.testing.assert_allclose(u[0]-u[2], edit, atol=1e-12)
        measured = play.motion(q[:, 1:], f, pose, shift)
        np.testing.assert_allclose(measured, trial['measured'], rtol=0., atol=1e-10)
        drive = play.effects(measured)[0]
        assert drive[0] > 0 > drive[1]


def test_sign_pair_protection_and_displaced_returns():
    d = archive.read(play.ROOT/'trials.json.gz')
    report = archive.read(play.ROOT/'results.json')
    for record in (d, report):
        assert all(archive.digest(k) == h for k, h in record['pins'].items())
    summary = score.summarize(d['rows'])
    assert summary == report['summary']
    assert summary['measured']['paired'] == 13
    assert summary['scores']['unchanged'] == summary['scores']['positive']
    assert summary['scores']['negative']['stable_lost'] == 1
    assert summary['scores']['negative']['losses'][0] == 2
    assert not summary['passes']


def test_loft_and_shift_checked_on_both_reads():
    v = np.zeros((3, 2, 5))
    v[1, :, 0], v[2, :, 0] = .08, -.08
    assert play.effects(v)[3].all()
    v[1, 0, 1] = .51
    v[2, 1, 2:] = [2., 2., 2.]
    assert not play.effects(v)[3].any()
