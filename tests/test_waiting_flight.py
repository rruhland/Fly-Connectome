"""Active observation and action clocks for CL1637 and CL1638."""
from copy import deepcopy
import gzip
import json

import pytest

from scripts.continual import prepare_flight_score as prep
from scripts.continual import waiting_flight_score as wait


@pytest.fixture(scope='module')
def panel():
    return [dict(base=wait.ref.source(g,'mixed','base',[])[0],
                 prepared=json.loads(gzip.decompress(prep.sim.path(g).read_bytes())),
                 **{m:wait.repeat.load(g,m) for m in wait.MODES}) for g in range(4)]


def test_onset(panel):
    for group in panel:
        for m,rows in group.items():
            for r in rows:
                result = wait.timing(r,m)
                if result['permission'] is not None:
                    assert result['start']==result['permission']+int(m!='base')
                else:
                    assert result['first_write'] is None


def test_cold_observations_not_available(panel):
    cold = deepcopy(panel[0]['cold'][0])
    mark = next(t for t in cold['trace'] if t['waiting']['windows'])
    assert not mark['started']
    mark['waiting']['windows'][0]['stamps'].append(mark['obs']['now'])
    with pytest.raises(AssertionError):
        wait.timing(cold,'cold')


def test_preparation(panel):
    results = [prep.compare({k:v[i] for k,v in group.items()}) for group in panel for i in range(7)]
    assert sum(r['early'] for r in results)==21
    for r in results[::7]:
        assert r['change'] is not None
        assert r['first_new_input'] is None or r['change']<r['first_new_input']


@pytest.mark.parametrize('module,modes',[(wait,wait.PLAYERS),(prep,(*wait.PLAYERS,'prepared'))])
def test_paired_scores(module,modes):
    stored = json.loads((module.ROOT/'results.json').read_bytes())
    grouped = [json.loads((module.ROOT/f'check-{g}.json').read_bytes()) for g in range(4)]
    cases = [r for b in grouped for r in b['rows']]
    assert len(cases)==28
    assert {k:wait.summary(cases,k) for k in modes}==stored['stats']
    assert [stored['stats'][k]['hits'] for k in modes]==[23,19,13,19][:len(modes)]
    assert stored['stats']['cold']['pre_choice_movement']==11
    if module is prep:
        assert {k:v for k,v in stored['vs_warm'].items() if v}=={'157013':1,'157023':-1}
        assert sum(b['proof']['reissued'] for b in grouped)==2100
    else:
        assert sum(b['proof'][k]['reissued'] for k in wait.MODES for b in grouped)==4200
