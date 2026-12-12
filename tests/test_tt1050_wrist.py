from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.experimental import tt1050_wrist as w
from scripts.experimental.tt18_view import CameraFit
from scripts.experimental.tt29_vision import Sighting
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_rotation_from_moving_pairs_and_checkpoint():
    rng = np.random.default_rng(1050)
    left = CameraFit(np.array([-.5,0.,0.]), np.eye(3), 265., 384, 288)
    offset = Rotation.from_rotvec([.15, -.27, .13]).as_matrix()
    fit = w.Registration()

    def sight(cam, point):
        return Sighting(cam.project(point)[:2], 2., False, 13)

    for i in range(96):
        nominal = CameraFit(rng.normal(size=3)*.09,
                            Rotation.from_rotvec(rng.normal(size=3)*.08).as_matrix(), 265., 384, 288)
        actual = CameraFit(nominal.eye, offset.T @ nominal.rotation, 265., 384, 288)
        point = rng.uniform([-.35,-.26,1.7], [.32,.24,2.7])
        a, b = sight(left, point), sight(actual, point)
        fit.observe(left, nominal, a, b)
        if i==47:
            restored = w.Registration(fit.checkpoint())
        elif i>47:
            restored.observe(left, nominal, a, b)
    np.testing.assert_allclose(fit.at(nominal).rotation, actual.rotation, atol=1e-4)
    assert fit.checkpoint()==restored.checkpoint()
    fit.observe(left, nominal, None, b)
    fit.observe(left, nominal, a, Sighting(b.center, 2., True, 13))
    assert fit.count==96


def verified(folder):
    p = Path('artifacts')/folder
    protocol, summary = p/'protocol.json', _read(p/'summary.json')
    assert summary['protocol']==_hash(protocol)
    assert all(_hash(Path(k))==h for k,h in _read(protocol)['pins'].items())
    return p, summary


def test_wrist_matched_trajectories():
    p, s = verified('tt1051_wrist_course')
    assert _hash(p/'calibration.json')==s['prior']
    assert _read(p/'calibration.json')['count']==82
    rows = _read(p/'records.json.gz')['results']
    assert len(rows)==10 and rows[1]['end_deg']<.02
    assert rows[0]['angles'][0][2]>45.
    roles = s['stats']
    assert roles['online']['incoming']==roles['fixed']['incoming']==116
    assert roles['online']['position_mm'][0]<2.
    assert roles['stale']['estimates']==0 and roles['mono']['position_mm'][0]>20.
    assert len({r['launch'] for r in rows})==10
    assert [{k:v for k,v in r.items() if k!='trace'} for r in rows]==s['runs']


def test_only_post_serve_legal_payments():
    p, s = verified('tt1052_wrist_live')
    for role, stats in s['stats'].items():
        f = p/f'{role}.json.gz'
        assert _hash(f)==stats['sha256']
        recs = _read(f)['records']
        assert [r['index'] for r in recs]==list(range(10,16))
        assert stats['scores']==[r['score'] for r in recs]
        for r in recs:
            sides = [side for tick, side in r['awards']]
            assert all(side==(-1)**i for i,side in enumerate(sides))
            assert max(0, sides.count(1)-1)==r['score']<=2


def test_wrist_only_complete_streaks():
    from scripts.experimental import tt1054_wrist_streaks as streaks
    from scripts.experimental.tt19_view_full_game import digest_json
    p = _read(streaks.PLAN)
    assert len(set(p['deck']['fingerprints'].values()))==24
    registration = _read(streaks.C.START)
    state = _read(streaks.live.player.DEFAULT)['state']
    scores = []
    for i in range(streaks.N):
        game = _read(streaks.path('wrist',i))
        assert game['protocol']==_hash(streaks.PLAN) and game['complete']
        assert game['before']==digest_json([state, registration])
        assert game['registration']==registration
        assert game['points'][-1]['reason']=='arm_fault'
        scores.append(streaks.match.verify_stream(game,p['deck'],i))
        state = game['end']['state']
    assert scores==[2,0,0,5,0,10,13,2]


def test_common_hardware_survey():
    p,s = verified('tt1055_two_tasks')
    assert s['runs']==_hash(p/'runs.json.gz')
    assert s['hardware']['lens_fovy']==134
    assert s['hardware']['blade_grip_m'] < -.003
    assert s['results']['hybrid']['drop']['score']==1
    assert [r['score'] for r in s['results']['hybrid']['tt']]==[2,2]


def test_matched_pilot_reissues():
    pilot, s = verified('tt1052_wrist_live')
    p = Path('artifacts/tt1053_wrist_verify')
    proof = _read(p/'summary.json')
    assert proof['protocol'] == s['protocol']
    assert proof['replays'] == 36 and proof['matched_openings'] == [True]*6
    assert proof['samples'] == 51563 and proof['controls'] == 6448
    assert proof['min_m'] > .014
    for role, stats in s['stats'].items():
        path = p/f'{role}.json'
        checked = _read(path)
        assert _hash(path) == proof['pins'][str(path)]
        assert checked['script'] == _hash(Path('scripts/experimental/tt1053_wrist_verify.py'))
        assert checked['source'] == _hash(pilot/f'{role}.json.gz')
        assert [r['score'] for r in checked['rows']] == stats['scores']
        assert all(not r['local_failures'] for r in checked['rows'])


def test_first_hybrid_streak_replays():
    from scripts.experimental import tt1054_review as review
    race = review.race
    state = _read(race.live.player.DEFAULT)['state']
    f = race.path('online', 0)
    game = _read(f)
    assert game['before'] == _read(race.path('wrist', 0))['before']
    assert race.match.verify_stream(game, _read(race.PLAN)['deck'], 0) == 253
    assert game['end']['state']['n'] == [197, 7488] and state['n'] == [196, 7237]
    assert game['end']['state']['lessons'] == state['lessons']
    assert game['registration']['count'] == 8580
    assert len(game['registration']['rows']) == 512
    for kind in ('replay', 'cad'):
        proof = review.receipt(race.ROOT/f'{kind}-online-00.json', game, f)
        assert proof['stretches'] == [187, 66] and proof['answered'] == 252
        assert [r['controls'] for r in proof['points']] == [17888, 6407]
        assert [r['contacts'] for r in proof['points']] == [374, 134]
    assert proof['samples'] > 194000 and proof['minimum_m'] > 0


def checked_fixture(audit, summary, script, n, gap):
    assert audit['script'] == _hash(Path('scripts/experimental')/script)
    assert audit['runs'] == summary['runs']
    rows = [r for c in audit['checks'].values() for r in [c['drop'], *c['tt']]]
    assert sum(r['samples'] for r in rows) == n
    assert min(r['gap'] for r in rows) > gap
    for index in range(2):
        assert len({c['tt'][index]['opening'] for c in audit['checks'].values()}) == 1
    for role, record in audit['checks'].items():
        if 'scores' in summary:
            scores = summary['scores'][role]
            n_drop, n_tt = scores['drop'], scores['tt']
        else:
            scores = summary['results'][role]
            n_drop = scores['drop']['score']
            n_tt = [r['score'] for r in scores['tt']]
        assert len(record['drop']['verified']) == n_drop
        assert [r['score'] for r in record['tt']] == n_tt


def test_shared_mount_and_grasp_replay():
    p, old = verified('tt1056_diagonal_brace')
    q, new = verified('tt1057_clear_fixture')
    assert old['runs'] == _hash(p/'runs.json.gz') and new['runs'] == _hash(q/'runs.json.gz')
    for k in ('lens_fovy', 'aperture', 'module_g', 'board_axes'):
        assert old['hardware'][k] == new['hardware'][k]
    assert old['hardware']['blade_grip_m'] < -.003 and new['hardware']['blade_grip_m'] > .0025
    proof = _read(Path('artifacts/tt1058_mount_audit/summary.json'))
    checked_fixture(proof, new, 'tt1058_mount_audit.py', 8667, .00249)


def test_single_angle_learnt_before_both_deployments():
    p, s = verified('tt1059_shared_calibration')
    assert _hash(p/'calibration.json') == s['calibration']
    assert _hash(p/'runs.json.gz') == s['runs']
    assert s['pairs'] == _read(p/'calibration.json')['count'] == 31
    assert s['degrees'][0] > 18 and s['degrees'][1] < .35
    assert s['scores']['learned-wrist']['drop'] == 7
    assert s['scores']['nominal-wrist']['drop'] == 1
    assert s['scores']['nominal-hybrid']['observed'] == 0
    proof = _read(p/'replay.json')
    checked_fixture(proof, s, 'tt1059_reissue.py', 12439, .00246)
    drop = proof['checks']['learned-wrist']['drop']
    unpaid, = drop['unpaid_terminal_contacts']
    assert unpaid['impact']['start'] > drop['verified'][-1][1]


def test_old_grasp_overlaps_both_jaws_at_reset():
    root = Path('artifacts/tt1054_wrist_streaks')
    fixture = _read(root/'fixture.json')
    assert fixture['script'] == _hash(Path('scripts/experimental/tt1054_fixture.py'))
    assert fixture['source'] == _hash(root/'online-00.json.gz')
    assert fixture['lens_fovy'] == 57
    assert [r['launch'] for r in fixture['resets']] == [8205, 3984]
    for row in fixture['resets']:
        parts = row['parts']
        assert parts['learner_gripper']['gap_m'] < -.0034
        assert parts['learner_moving_jaw_so101_v1']['gap_m'] < -.002
        assert parts['learner_wrist_camera_mount']['gap_m'] > .05
        assert parts['learner_wrist_camera']['gap_m'] > .06


def test_long_pairs_memory_chain_and_live_openings():
    from scripts.experimental import tt1054_review as summary
    check = summary.review()
    assert check == _read(summary.race.ROOT/'paired.json')
    assert check['omitted'] == ['fixed']
    hybrid = check['results']['online']
    wrist = check['results']['wrist']
    assert hybrid['scores'] == [253, 87, 45, 8, 51, 22, 151, 44]
    assert hybrid['total'] == 661 and hybrid['median'] == 48
    assert wrist['total'] == 32 and wrist['median'] == 2
    assert hybrid['longest_point'] == 187 and wrist['longest_point'] == 13
    assert hybrid['games'][-1]['calibration_pairs'] == 22145
    assert hybrid['games'][-1]['timing_counts'] == [204, 7892]
    assert hybrid['games'][-1]['routing_examples'] == 273
    for a, b in zip(hybrid['games'], wrist['games'], strict=True):
        assert a['opening_events'] == b['opening_events']
        assert a['returns'] > b['returns']
        assert a['regenerated'] > 0 and b['regenerated'] > 0
        assert b['calibration_pairs'] == 82
