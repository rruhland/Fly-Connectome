"""Public replay and complete game checks for CL1744."""
from copy import deepcopy
import json

import numpy as np
import pytest

from scripts.continual import forecast_competition_native as run
from scripts.continual import forecast_competition_score as score
from scripts.continual.forecast_competition_native import ROOT, motor


@pytest.fixture(scope='module')
def records():
    source = run.read(score.BRANCHES)
    result = json.loads(score.RESULT.read_text())
    assert result['source']==run.digest(score.BRANCHES)
    return source,result


def test_prior_and_directional_error():
    first = motor.Surprise()
    fixed = motor.Surprise(True)
    v,w = np.eye(5)[:2]
    before = first.score(v)
    assert first.score(w)==pytest.approx(6.25)
    first.observe(2*v)
    fixed.observe(2*v)
    assert first.score(v)<before<first.score(w)
    assert first.n==1 and fixed.n==0 and fixed.score(v)==before
    assert first.score(v)==pytest.approx(6/4.8)


def test_joint_limits_and_prefix():
    limits = np.array([np.ones(5),-np.ones(5),np.ones(5)])
    start = np.zeros(5)
    original = np.full((46,5),.6)
    raw = -original
    proposal = motor.cal.reconcile(original,raw)
    np.testing.assert_array_equal(proposal[:4],original[:4])
    assert abs(proposal).max()<=.8
    u = original.copy()
    u[11:] = -.3
    np.testing.assert_allclose(motor.travel(u,start,limits),.7)
    np.testing.assert_array_equal(start,0.)


def test_complete_chronology(records):
    source,result = records
    assert result['commands']==111692
    assert not source['blocked'] and len(source['branches'])==8
    assert [(r['i'],r['panel'],r['role']) for r in source['rows']]==[
        (i,k,r) for i in range(24) for k in (914,1102) for r in motor.ROLES]
    for panel in result['panels'].values():
        count = 0
        for row in panel['rows']:
            for q in row['checks']['carry']['short']:
                assert q['n']==count+q['leg']-1
                assert q['use']==(q['score']>motor.CUTOFF)
            count += row['checks']['carry']['labels']
            assert all(s['n']==0 for s in row['checks']['fixed']['short'])
            assert all(s['n']==s['leg']-1 for s in row['checks']['reset']['short'])
        assert count==panel['summaries']['carry']['offers']


def test_shared_observations_and_changed_award(records):
    source,result = records
    a,b = [source['branches']['1102-13-'+role] for role in ('carry','reset')]
    changed = score.compare(a,b)
    assert (changed['first'],changed['leg'],changed['direct'],changed['delta'])==(265,3,-1,-8)
    fake = deepcopy(a)
    fake['points'][0]['obs'][265][2][0] += .001
    with pytest.raises(AssertionError):
        score.compare(fake,b)


def test_serve_and_opponent_miss(records):
    source,_ = records
    g = source['branches']['1102-12-carry']
    assert len(g['points'])==2
    a,b = g['points']
    assert a['closing_count']==b['opening_count']==3
    grade = score.judge(g)
    assert grade['partner_faults']==1 and grade['awards']==8
    assert grade['offers']==9 and b['reason']=='arm_fault'


def test_labels_and_abolition(records):
    source,result = records
    deletion = json.loads((ROOT/'deletions.json').read_text())
    assert all(run.digest(p)==h for p,h in deletion['pins'].items())
    for i in (12,13):
        row = result['panels']['1102']['rows'][i]
        s = row['checks']['carry']['short'][0]
        terms = deletion['decisions'][str(row['id'])]
        c = terms['checks']
        assert c['all']['score']==pytest.approx(s['score'])
        assert s['raw_error']<s['rolling_error']
        assert c['only_short']['score']>motor.CUTOFF>c['only_long']['score']
        assert all(q['score']<motor.CUTOFF for q in terms['omit'].values())
        assert c['rotate']['score']>motor.CUTOFF


def test_native_commitments(records):
    source,_ = records
    witness = json.loads((ROOT/'witness.json').read_text())
    for record in (source,witness):
        assert all(run.digest(p)==h for p,h in record['pins'].items())
    assert {'1102-13-carry','1102-13-reset'} <= witness['proofs'].keys()
    for key,proof in witness['proofs'].items():
        g = source['branches'][key]
        assert score.judge(dict(g,proof=proof))['replayed']
        assert proof[-1]['count']['closing']==g['returns']


def test_aggregates(records):
    _,result = records
    for k,expected in [('914',[113,97,97,97]),('1102',[115,106,116,116])]:
        panel = result['panels'][k]
        assert panel['n']==24
        assert [sum(r['scores'][role] for r in panel['rows']) for role in score.ROLES]==expected
        assert all(s['zeros']==0 for s in panel['summaries'].values())
        for role,stats in panel['contrasts'].items():
            assert score.summarize([r['vs'][role] for r in panel['rows']])==stats
            assert stats['gained']-stats['lost']==stats['direct_gain']-stats['direct_loss']+stats['later']
