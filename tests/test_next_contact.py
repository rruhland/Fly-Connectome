import pytest

from scripts.continual import next_contact as study
from scripts.continual.camera_carry import sim


def test_observed_timing_is_for_the_third_contact():
    d = study.load(study.ROOT/'results.json',set())
    assert d['pooled']==study.summarize(sum(d['data'].values(),[]))
    for panel in (study.first,study.fresh):
        records = {r['seed']:r for r in d['data'][panel.ROOT.name]}
        for g in range(4):
            for r in sim.play.read(panel.path(g)):
                if r['role']!='nearest' or r['level'] is None:
                    continue
                row = records.pop(r['seed'])
                if len(r['contacts'])<3:
                    assert row['error'] is None and row['third']=='missing'
                    continue
                stamp = r['contacts'][2]['time']
                before = [t['estimate'] for t in r['trace'] if t['i']/30<stamp and t['estimate'] is not None]
                if before:
                    assert row['error']==pytest.approx(1000*(before[-1]-.5-stamp))
                else:
                    assert row['error'] is None
        assert not records
