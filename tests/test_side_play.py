"""CL1794. Monitor original masks, both measured recoveries and subsequent movement."""
import json
import gzip
import sys

import pytest

sys.setrecursionlimit(max(sys.getrecursionlimit(),6500))
from scripts.continual import side_play as study, side_play_score as audit
from scripts.continual import side_play_results as summary


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


@pytest.fixture(scope='module')
def records():
    return [r for i in range(0,28,4) for r in read(study.ROOT/f'checks-{i}.json.gz')['rows']]


def test_no_substitution_in_held_controls(records):
    assert len(records)==28
    for r in records[24:]:
        for k in study.ROLES:
            assert not r[k]['marks'] and r[k]['changed'] is None


def test_learning_credit_and_control_cost(records):
    result = summary.results(records)
    assert result['distinct']==[178424] and result['diagnostic'] and not result['smooth']
    assert result['changed']==[178405,178406,178407,178408,178423,178424]
    assert [result['stats'][k]['n'] for k in summary.ROLES]==[31,41,43]
    assert [result['stats'][k]['measured']['rapid'] for k in summary.ROLES]==[11,28,32]


def test_prior_visibility_and_decision_deadline(records):
    for r in records[:24]:
        for role in study.ROLES:
            ledger = json.loads((study.ROOT/role/f"cost-prior-{r['i']}.json").read_bytes())
            removed = {t['stamp'] for t in ledger['log'][0] if t['remove']}
            assert not any(v['stamp'] in removed for v in ledger['ledger'] if v.get('ordinary'))
            for x in r[role]['marks']:
                assert x['stamp'] not in removed and x['received']-x['stamp']>=.009
                assert study.offer(x['data'],role)==x['measured']


def test_last_decisive_mark():
    path = 'prior-23.json.gz'
    r, = read(study.ROOT/'moving'/path)
    old, = read(study.study.ROOT/path)
    cost = json.loads((study.ROOT/'moving'/'cost-prior-23.json').read_bytes())
    result = audit.compare(old,r,cost['ledger'])
    assert len(result['marks'])==2
    last = result['marks'][-1]
    assert study.offer(last['data'],'rest') is None
    assert study.offer(last['data'],'moving') is not None
    assert r['contacts'][1]['speed']>.1 and r['contacts'][2]['speed']>.1
    assert r['contacts'][3]['speed']<0
    r['trace'][0]['issued'][0]+=1.
    with pytest.raises(AssertionError):
        audit.compare(old,r,cost['ledger'])
