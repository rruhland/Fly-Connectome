import pytest

from scripts.continual import departure as d
from scripts.continual.departure_score import summarize


def test_edge_accounting_and_repeated_contacts():
    group=d.play.read(d.ROOT/'part-0.json.gz')['rows']
    assert len(group)==52
    for r in group:
        assert len(r['events'])==len(r['active'])+(r['end']=='edge')
        for j,e in enumerate(r['events']):
            assert len(e['impulses'])==j
            for axis in range(2):
                impulse=sum(i[axis] for i in e['impulses'])
                total=e['launch'][axis]+impulse+e['shift'][axis]-e['face'][axis]+e['tilt'][axis]
                assert total==pytest.approx(e['offset'][axis],abs=1.e-9)


def test_no_pair_credit_without_both_hits():
    r=d.play.read(d.ROOT/'part-0.json.gz')['rows'][0]
    assert summarize([dict(r,active=[False,True])])['pair']['n']==0
    assert summarize([dict(r,active=[False,False,True])])['pair']['n']==0
    assert summarize([dict(r,active=[False,True,True])])['pair']['n']==1
