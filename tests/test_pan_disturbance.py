"""CL1673. Disturbance placement, exact cancellation and paired reporting."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual import pan_disturbance as run
from scripts.continual import pan_disturbance_score as score


class Idle:
    def __init__(self, correct):
        self.requests = []
        self.phase = 0
        self.correct = correct
        limits = np.array([[.08]*5, [-1.]*5, [1.]*5])
        self.player = SimpleNamespace(bank=SimpleNamespace(limits=limits))

    def point(self):
        pass

    def step(self,receipt,x,q,ref):
        self.phase += 1
        return -ref/.08 if self.correct else np.zeros(5)


@pytest.mark.parametrize('sign',run.SIGNS)
@pytest.mark.parametrize('correct',(True,False))
def test_earned_award_and_exact_cancellation(sign,correct):
    subject = run.Disturbance(Idle(correct),'original',{},sign)
    ref = np.zeros(5)
    subject.point()
    for tick in range(12):
        command = subject.step(tick in (2,6,9),None,None,ref)
        ref = ref+.08*command
        expected = sign*run.COUNT if tick==6 else 0.
        np.testing.assert_allclose(ref,[expected,0.,0.,0.,0.],atol=1.e-15)
    assert subject.at==6


def test_accounting_omits_missing_comparator():
    rows = [dict(i=21,role='original',sign=1,at=17,nominal=8,awards=10),
            dict(i=21,role='updating',sign=1,at=17,nominal=30,awards=9)]
    result = score.evaluate(rows)
    assert result['triples']==0 and result['unmatched']==2
    assert not result['preserved']
    assert not result['head_to_head']['rigid']
    assert result['head_to_head']['original'][0]['verdict']=='reversed'


def test_archive_and_nominal_locks():
    assert run.scoring.digest(run.ROOT/'PROTOCOL.md')==run.LOCK
    assert run.scoring.digest(run.policy.ROOT/'files.sha256')==run.MANIFEST
    result = json.loads((run.ROOT/'results.json').read_text())
    assert all(run.scoring.digest(k)==v for k,v in result['pins'].items())
    assert result['summary']==score.evaluate(result['rows'])
    assert result['rows'][1]['nominal']==30
    assert all(r['landings'][0]==0 and r['peak_pan_counts']>0 for r in result['rows'])


def test_first_later_write_threshold_excludes_roundoff():
    a = np.zeros((5,5))
    b = a.copy()
    b[0,2] = 1.e-14
    b[3,1] = -2.e-8
    assert score.first_change(a,b,11,1.e-10)==14
    assert score.first_change(a,b,11,1.e-7) is None


def test_locked_first_case_and_figure():
    from scripts.continual import pan_disturbance_plot as plot
    data = json.loads((run.ROOT/'results.json').read_text())
    winners = [r for r in data['rows'] if r['i']==21]
    assert [r['awards'] for r in winners]==[14,11,10,5,17,15]
    assert not data['summary']['preserved']
    assert all(r['cue_shift']==0 for r in winners)
    assert (run.ROOT/'landings.svg').read_text()==plot.chart(data['rows'])
    for r in winners:
        if r['role']=='rigid':
            assert r['swap']['peak_reference']==0.
        elif r['role']=='updating':
            assert r['first_rate_change']==r['swap']['t']<r['first_camera_change']
