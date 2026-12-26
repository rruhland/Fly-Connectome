"""CL1623. Synthetic timing, label and correction checks. No simulator dependency."""
import numpy as np
import pytest

from scripts.continual import table_context as run, table_context_score as score


def test_protocol_locked_and_no_panel_wraparound():
    assert run.scoring.digest(run.ROOT/'PROTOCOL.md') == run.LOCK
    assert len(set(run.ASSIGN))==6
    assert all(i+max(run.SHIFTS)<24 for panel,i in run.ASSIGN)


def test_onset_aligned_at_own_clock_then_recovers_each_joint():
    original = np.full((14,6), .1)
    original[:,5] = 0
    donor = np.tile([-.1,.3,-.2,.5,-.5,0.], (4,1))
    crossed = run.substitute(original, donor)
    np.testing.assert_allclose(crossed[:4], donor)
    np.testing.assert_allclose(crossed[4:8], 2*original[:4]-donor)
    np.testing.assert_allclose(crossed[:8].sum(axis=0), original[:8].sum(axis=0))
    np.testing.assert_array_equal(crossed[8:], original[8:])
    assert not crossed[:,5].any()
    np.testing.assert_array_equal(run.substitute(original, original), original)


def test_onset_residual_visible_if_correction_clips():
    original = np.full((10,6),.8)
    donor = -original
    crossed = run.substitute(original, donor)
    assert abs(crossed).max() == .8
    assert np.all(abs((crossed-original).sum(axis=0)) > 6)
    with pytest.raises(ValueError):
        run.substitute(original[:7], donor)


def test_delayed_stereo_ignores_future_and_stale_information():
    def frame(t, value):
        x = None if value is None else [[value, value], [value, value]]
        return dict(t=t,centers=x)
    frames = [frame(5, 40), frame(6, 3), frame(10, 4), frame(12, None), frame(14, 6),
              frame(16,7), frame(18, 8), frame(19, 9), frame(22, 20)]
    np.testing.assert_array_equal(score.delayed(frames, 20), [8]*4+[2]*4)
    np.testing.assert_array_equal(score.delayed(frames[:3], 20), [4]*4+[1]*4)
    assert score.delayed(frames[:3], 21) is None
    assert score.delayed(frames[5:], 20) is None


def test_predictor_ignores_opening_offsets_and_abstains_if_missing():
    def group(base):
        return [(np.array([base+i]), np.full(7, 5.*base+i)) for i in (0,1)]
    model = score.fit([group(0), group(2)])
    swapped = score.fit([group(5), group(-7)])
    assert model == swapped
    comp = score.contrast(model, *group(100))
    assert comp['action_error']['visual'] < comp['action_error']['blind']
    assert comp['action_error']['rotated'] > comp['action_error']['blind']
    missing = score.contrast(model, (None,np.zeros(7)), group(2)[1])
    assert not missing['available'] and len(set(missing['cue_error'].values()))==1
    assert not score.score_model([comp]*3+[missing])['advance']
    assert score.score_model([comp]*4)['advance']


def test_motion_is_measured_separately_from_request():
    commands = np.array([[0.]*5,[.1]*5,[-.1]*5,[.1]*5,[.1]*5])
    q = np.array([[0.]*5, [.02]*5, [.04]*5, [.06]*5, [.08]*5])
    summary = score.motion(commands, q)
    assert summary['command_turns']==[2]*5 and summary['encoder_turns']==[0]*5
    assert summary['jerk_per_speed'] < 1.e-9
    assert summary['speed_rms'] == pytest.approx(1.2)


def test_stored_outcomes_and_landings():
    """Check paired results from native events, including early termination of reissue."""
    import json
    from math import dist
    from statistics import median

    data = score.load(run.ROOT/'trials.json.gz')
    practice = score.load(score.PRACTICE)
    actual = score.summarize(data['rows'], practice['rows'])
    report = json.loads((run.ROOT/'results.json').read_text())
    assert all(actual[k] == report[k] for k in actual)
    assert len(data['rows']) == 12 and actual['opportunity'] == 5
    assert not actual['visual']['advance']
    distances = []
    for branch in data['rows']:
        if branch['shift']==0:
            continue
        events = branch['events'], branch['cross']['events']
        near = [[e['time'] for e in seq if e['kind']=='contact' and e['side']==1] for seq in events]
        assert near[0]==near[1] and len(near[0])==2
        paid = [[e for e in seq if e['kind']=='legal_return' and e['side']==1] for seq in events]
        assert len(paid[0])==len(paid[1])
        if len(paid[0])==3:
            distances.append(dist(*(seq[-1]['location'][:2] for seq in paid)))
    assert len(distances)==5
    assert [round(1000*f(distances)) for f in (min,median,max)]==[10,30,67]


def test_reissue_pins_and_digest_match():
    import json
    audit = json.loads((run.ROOT/'verification.json').read_text())
    report = json.loads((run.ROOT/'results.json').read_text())
    for archive in (audit, report):
        assert all(run.scoring.digest(k)==v for k,v in archive['pins'].items())
    rows = score.load(run.ROOT/'trials.json.gz')['rows']
    assert len(audit['checked']) == len(rows)
    for verification, row in zip(audit['checked'], rows, strict=True):
        crossed = row['cross']
        assert verification['events']==crossed['verified']
        assert verification['steps']==len(crossed['q'])
