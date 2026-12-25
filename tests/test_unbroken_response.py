import json

from scripts.continual import unbroken_response_score as session, paddle_crossing_score as crossed


def test_joint_models_recover_from_encoder_and_write_history():
    result = json.loads((session.ROOT/'results.json').read_text())
    arms = json.loads(session.study.corrected.STATE.read_text())
    rows = session.sim.play.read(session.run.path(0))
    for role in session.ROLES:
        history = [r for r in rows if r['role']==role]
        counts = session.dense(history,arms)
        assert counts==result['updates'][0][role]
        if role=='startup':
            assert counts[0]>0 and not any(counts[1:])
    assert all(not check['pairs'] for check in result['checks'].values())


def test_paddle_assignment_recovers_the_original_and_preserves_the_misses():
    result = json.loads((crossed.ROOT/'results.json').read_text())
    original = json.loads((session.ROOT/'results.json').read_text())
    assert all(result[k]==v for k,v in crossed.grade(result['groups']).items())
    assert result['passed'] and len(result['common'])==24
    for i,k in enumerate(crossed.ROLES):
        assert not result['held'][k] and not result['early'][k]
        current = result['scores'][k]
        assert current['all']['misses']==8
        prior = original['sessions']['carry'][i]
        assert all(current['cells'][i][m]==v for m,v in prior.items())


def test_missed_start_evidence_is_reproducible_across_paddles():
    from scripts.continual import start_visibility
    d = json.loads((start_visibility.ROOT/'results.json').read_text())['results']
    rows = session.sim.play.read(session.run.path(1))
    assert [start_visibility.inspect(r) for r in rows if r['role']=='carry']==d['carry']['rows'][9:18]
    def outcomes(k):
        return {r['seed']:r['stage'] for r in d[k]['rows'] if not r['held']}
    for k in crossed.ROLES:
        assert outcomes(k)==outcomes('carry')
        assert 'started' not in d[k]['held']
