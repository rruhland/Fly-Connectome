import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from scripts.continual import branch_rates as a, branch_rates_screen as screen
from scripts.continual import late_credit, late_credit_screen as later
from scripts.continual import response_drive as out, response_drive_screen as signed
from scripts.continual import response_drive_motion as motion


def example():
    return next(e for h in a.films.film.histories([]) for e in h
                if e['frames'] and e['ratio']>.71)


def test_early_evidence_waits_for_two_different_samples():
    e = example()
    frames = e['frames']
    j,r = a.evidence(frames)
    assert j<e['cut']-e['r']['start'] and r>0
    assert a.evidence(frames[:j])==(j,None)
    fast = a.design(e,'fast')
    slow = a.design(e,'delay')
    assert not np.any(fast[:j,3:5])
    assert fast[j,3:5].sum()==1 and not np.any(slow[:,3:5])
    np.testing.assert_array_equal(fast[j,3:5][::-1],a.design(e,'reverse')[j,3:5])
    e['ratio'] = .55
    np.testing.assert_array_equal(a.design(e,'fast')[:j+1],fast[:j+1])


def test_late_recovery_requires_available_revision_and_crossing():
    e = example()
    for design,threshold in [(late_credit.basis,-3.),(out.design,0.)]:
        z = design(e)
        h = np.array([f['choice']['originalH'] for f in e['frames']])
        assert not z[:e['cut']-e['r']['start']].any()
        assert not z[h>threshold].any() and z.any()
        assert not design(dict(e,ratio=.65)).any()
        assert not design(dict(e,cut=e['stop'])).any()


def test_only_consecutive_eligible_impacts_earn_reward():
    y = np.zeros((5,16,7))
    y[:,1,:4] = [.1,.05,.01,.4]
    y[1,1,0] = .05
    y[2,1,3] = .8
    y[3:,2,:4] = [.11,.06,.01,.6]
    y[4,1,1] = .01
    scores = a.utility(y,.8)
    assert scores[3]>scores[0]>max(scores[[1,2,4]])
    np.testing.assert_array_equal(a.run.fit.prev.count(y,.8),[1,0,0,2,0])


def test_turn_threshold_and_quiet_steps():
    q = np.array([0.,.2,.2,.0,.08,.29,.29,.2,-.1])[:,None]
    assert motion.total(q)==2
    assert a.turns(q[None]).item()==2
    rng = np.random.default_rng(1688)
    x = np.cumsum(rng.normal(0,.16,(36,40,3)),axis=1)
    np.testing.assert_array_equal(a.turns(x),[motion.total(t) for t in x])


def test_signed_memory_centers_on_table_prior():
    prior = out.body(out.run.start(1)[0])
    assert out.read(prior,prior)==0.
    a1 = out.read(prior+[.2,-.2,0],prior)
    a2 = out.read(prior+[-.2,.2,0],prior)
    np.testing.assert_allclose(out.gains(a1,'signed'),out.gains(a2,'signed')[::-1])
    np.testing.assert_allclose(out.gains(a1,'size'),out.gains(a2,'size'))
    with pytest.raises(ValueError):
        out.gains(0.,'future')


@pytest.mark.parametrize('m,count',[(screen,2),(later,2),(signed,4)])
def test_references_and_each_saved_score(m,count):
    d = json.loads(gzip.decompress((m.ROOT/'screen.json.gz').read_bytes()))
    assert a.src.pins(list(map(Path,d['pins'])))==d['pins']
    assert len(d['rows'])==count
    with patch.object(screen,'MODES',m.MODES):
        for k,rows in d['rows'].items():
            assert len(rows)==24
            assert screen.summarize(rows)==d['stats'][k]
            for r in rows:
                assert np.all(np.array(r['hits'])>=r['floor'])
                assert np.all(np.array(r['hits'])>=r['high'])


def test_monotone_practice_with_elite_retention():
    for root,names in [(a.ROOT,a.MODES),(late_credit.ROOT,late_credit.KINDS),(out.ROOT,out.MODES)]:
        for name in names:
            d = json.loads((root/f'{name}.json').read_bytes())
            assert a.src.pins(list(map(Path,d['pins'])))==d['pins']
            value = [t['value'] for t in d['trace']]
            assert np.all(np.diff(value)>=-1.e-10)


def test_issued_and_measured_turns_are_distinct():
    d = json.loads((out.ROOT/'motion.json').read_bytes())
    assert a.src.pins(list(map(Path,d['pins'])))==d['pins']
    prev,new = [d['stats']['1692']['all'][k] for k in ('erase','signed')]
    assert prev[1]>new[1] and prev[2]<new[2]
