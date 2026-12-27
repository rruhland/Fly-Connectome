"""CL1757. Check causal update boundaries, measurements and native comparisons."""
from copy import deepcopy
import json

import numpy as np
import pytest

from scripts.continual import prefix_calibration_score as score
from scripts.continual.prefix_calibration_score import ROOT, source, job, policy, grade


@pytest.fixture(scope='module')
def records():
    data = job.read(job.PATH)
    result = json.loads(score.RESULT.read_text())
    preview = json.loads(job.check.SCREEN.read_text())
    for record in (data,preview,result):
        assert all(source.digest(path)==value for path,value in record['pins'].items())
    return data,result,preview


def request(length, target=None):
    rec = dict(length=length,weight=.5,delta=[.02,0.,0.,0.,0.,0.])
    if target is not None:
        rec['later'] = [target,0.,0.,0.,0.,0.]
    return dict(choice=dict(f=[0.]*6),revision=rec)


def test_first_short_and_no_post_decision_leakage():
    seq = [request(6,.02),request(4,.03),request(12,2.)]
    base = policy.optical.Gain()
    a,n = policy.commit(base,2,seq)
    b,m = policy.commit(base,2,seq[:2])
    assert n==m==4 and vars(a)==vars(b)
    assert base.norm==1 and base.read()==0
    full = deepcopy(base)
    for row in seq:
        policy.learn(full,row)
    assert full.norm>a.norm and full.read()!=a.read()


def test_absent_measurement_still_closes_interval():
    base = policy.optical.Gain()
    empty,n = policy.commit(base,4,[request(2),request(6,.3)])
    assert empty.norm==1 and n==4
    whole,n = policy.commit(base,4,[request(6),request(5,.3)])
    assert whole.norm>1 and n==5


def test_matched_statistics(records):
    data,result,preview = records
    assert preview['advance'] and preview['equal']==[True]*19
    assert result['n']==24 and all(result['equal']) and data['blocked'] is None
    for i in range(result['n']):
        a,b = data['rows'][2*i:2*i+2]
        assert (a['role'],b['role'])==job.ROLES
        assert a['kept']==b['kept']==result['checks']['early']['history'][i]['kept']
    assert result['checks']['early']['history'][-1]['judge_n']>result['checks']['omit']['history'][-1]['judge_n']


def test_measurement_coverage(records):
    _,result,preview = records
    first = preview['panels']['930']
    assert first['kept']==135 and first['labels']==199 and first['opportunities']==19
    assert first['scores']['prefix']['mean']<first['scores']['reset']['mean']
    for k,q in result['checks'].items():
        saved = q['evidence']['durable']
        live = q['evidence']['temporary']
        assert saved['labels']+live['labels']==result['scores'][k]['offers']
        assert saved['weight']/(saved['weight']+live['weight'])==pytest.approx(q['weight'])
        assert saved['faults']+live['faults']==24
        assert q['stats']['reset']['one_count']<=q['stats']['reset']['changed']
        for d in q['decisions']:
            assert d['n']<=8 and d['age']<=4
            for probe in d['probes'].values():
                assert probe['changed']==(probe['peak_command']>0.)


def test_calibration_intervention_and_gains(records):
    _,result,_ = records
    primary = result['contrasts']['primary']
    assert primary['direct_gain']==2 and primary['direct_loss']==0
    assert primary['total']==5 and primary['without_best']==1
    for row in result['rows']:
        pair = row['changes']['primary']
        if pair['first'] is not None:
            assert pair['raw']==[True,False] and pair['gain'][0]==pair['gain'][1]
        assert row['scores']['early']-row['scores']['omit']==pair['delta']
    assert result['contrasts']['ordinary']['total']==-12
    assert not result['passed']


def test_all_saved_trajectories(records):
    data,results,_ = records
    archive = source.games()
    uploads = job.read(job.parent.PATH)['branches']
    for row in data['rows']:
        old = archive[row['i']]
        key = row['source']
        pool = job.pool(old,uploads,row['i'])
        game = pool[key] if key in pool else data['branches'][key]
        award = grade.judge(game)['awards']
        assert award==results['rows'][row['i']]['scores'][row['role']]
        assert grade.compare(game,old)['first']==row['first']


def test_native_replay(records):
    data,results,_ = records
    witness = json.loads((ROOT/'witness.json').read_text())
    assert all(source.digest(p)==h for p,h in witness['pins'].items())
    assert {'6-omit','15-early','15-omit'}<=witness['proofs'].keys()
    for key,proof in witness['proofs'].items():
        game = data['branches'][key]
        assert grade.judge(dict(game,proof=proof))['replayed']
        assert sum(p['steps'] for p in proof)==sum(len(p['actions']) for p in game['points'])
