import numpy as np
from scripts.continual import stroke_feedback as s


def test_cutoff(monkeypatch):
    def encounter(arm,shift,trace):
        assert len(trace)==3
        return dict(time=1.,entered=True)
    monkeypatch.setattr(s.optical,'encounter',encounter)
    packet = [0.,0.,0.,0.,3.,2.]
    out = s.read(None,None,20,[0]*5,[(j,packet) for j in range(22,27)],22)
    assert out['packets']==1 and out['estimate'][1] is None
    assert np.isfinite(out['estimate'][0]).all()


def test_replay():
    data = s._read(s.ROOT/'results.json')
    assert data.pop('cpu')>0 and data==s.report()
    assert data['pooled']['all']['n']==85
    assert sum(a['n'] for k,a in data['pooled'].items() if k in ('failed','wins','misses'))==85
