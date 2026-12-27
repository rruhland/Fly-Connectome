"""Audit new launches, retained optical state and distinct timing estimates."""
import json

import pytest

from scripts.continual import fresh_effort as job, fresh_effort_score as score


@pytest.fixture(scope='module')
def result():
    return json.loads(score.RESULT.read_bytes())


def test_deck_and_continuations():
    x = json.loads((job.ROOT/'launches.json').read_bytes())['table']
    assert sum(t['commands'] for t in x.values())==52353
    for t in x.values():
        assert len(set(t['ids']))==27 and len(t['ids'])==28
        assert len(set(t['playable']))==len(t['playable'])==24
        assert t['ids']==x['original']['ids']


def test_timing_is_a_separate_memory(result):
    fixed,update = [result['data'][k]['learning'] for k in ('fixed','update')]
    assert fixed['final']==159 and update['final']==302
    for j,(a,b) in enumerate(zip(fixed['rows'],update['rows'],strict=True)):
        assert a['n']==159 and b['n']==159+j
        assert a['estimate']==b['alternate']
        assert b['estimate']==a['alternate']
        assert a['wanted']==b['wanted']
    assert update['switched']==0
    assert sum(r['estimate']!=r['alternate'] for r in update['rows'])==139


@pytest.mark.parametrize('role',job.ROLES)
def test_whole_history(role,result):
    previous = None
    for i in range(24):
        r = job.read(job.path(role,i))
        if i:
            assert r['before']==previous
        else:
            assert r['before']['n']==0
        previous = r['after']
        assert r['game']['history']==previous['n']
        job.audit.judge(r['game'])
    s = result['data'][role]
    assert s['complete']==24 and s['zeros']==0 and s['median']==5
    assert s['fallback']==0 and s['replies']==1


def test_restarts_and_changed_prefix():
    a,b = [job.read(job.path(role,17))['game'] for role in ('update','original')]
    assert score.first(a,b)['point']==2
    assert score.first(a,b)['direct']==1
    a['points'][0]['opening_count'] += 1
    with pytest.raises(AssertionError):
        score.first(a,b)
    with pytest.raises(AssertionError):
        job.audit.judge(a)


def test_timing_and_optical_separation(result):
    assert not result['advance']
    other = result['effects']['original']
    assert (other['net'],other['trim'])==(14,4)
    assert (other['timing'],other['optical'])==(7,6)
    assert result['effects']['fixed']['windows']=={}
    rows = other['rows']
    assert sum(r['delta'] for r in rows if r['change'] and not r['change']['preparation'])==0
    assert score.decision(result['data'],result['effects'])['gates']==result['gates']
