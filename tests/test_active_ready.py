import json
from scripts.continual import active_ready_score as score
from scripts.continual import support_history as retention, support_relock as relock


def test_records_include_failed_wait_and_movement():
    d = json.loads((score.ROOT/'results.json').read_text())
    assert score.grade(d['groups'], d['waits'])['checks'] == d['checks']
    assert not d['passed'] and not d['checks']['permission'] and not d['checks']['motion']
    for k in score.ROLES:
        assert len(d['groups'][k]) == 12 and len(d['waits'][k]) == 4
        assert [r['seed'] for r in d['waits'][k] if r['allowed'] and r['wrote']] == [89812]
    assert d['effects']['zero']['pair_wins'] == 4
    assert d['effects']['zero']['pair_losses'] == 0
    assert d['effects']['frozen']['triple_wins'] == 2


def sample(read, shift, grant=False, lock=False):
    return dict(lock=lock, gate=dict(read=read, departure=2., evidence=shift is not None,
                shifts=[shift, None], verified=grant))


def test_cannot_authorize_or_postpone_a_grant():
    history = [sample(0., 1.1), sample(.03, None), sample(.06, .2, True)]
    assert relock.decisions(history) == dict(original=.06, retained=None, relock=None)
    history[1]['lock'] = True
    assert relock.decisions(history) == dict(original=.06, retained=None, relock=.06)
    assert relock.decisions(history[:2]) == dict(original=None, retained=None, relock=None)
    assert relock.decisions(history+[sample(.09, .1, True, True)]) == relock.decisions(history)


def test_challenge_replays_retain_unresolved_cases():
    data = json.loads((retention.ROOT/'results.json').read_text())
    assert data['positives']['grants'] == data['positives']['retained'] == 70
    assert data['scores']['CL816']['hidden']['retained'] == 2
    assert data['scores']['CL898']['carry']['blocked'] == [89812]


def test_pause_rearms_only_after_a_new_lock():
    d = json.loads((relock.ROOT/'results.json').read_text())
    assert d['retained']['abort']['grants'] == 1
    assert d['relock']['abort'] == d['original']['abort']
    assert d['relock']['drop'] == d['original']['drop']
    assert sum(d['original'][k]['grants'] for k in ('carry', 'gravity')) == 3
    assert sum(d['relock'][k]['grants'] for k in ('carry', 'gravity')) == 0
    assert d['relock']['hidden']['grants'] == 2


def test_closed_loop_guard_regression():
    rows = [r for i in range(4)
            for r in check_load(relock.ROOT/f'replay-{i}.json')['rows']]
    assert [r['seed'] for r in rows if not r['identical']] == [89812]
    assert all(not r['started'] and not r['changed'] for r in rows if r['level'] is None)
    assert all(r['changed'] == r['original'] for r in rows if r['level'] is not None)


def check_load(path):
    return score.audit.load(path, set())
