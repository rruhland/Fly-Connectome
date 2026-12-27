import numpy as np
import pytest

from scripts.continual import flight_narrow as p, flight_narrow_score as s


def test_rejection_clears_every_anchor():
    eye = p.audit.measured_gap.Gap()
    eye.lock = np.array([0.,0.,20.,0.,0.])
    eye.anchor = eye.previous = (0.,.1,.15)
    eye.gaps = 1
    view = dict(stamp=.06,ball=[1.,1.,29.],face=[1.,1.,75.])
    assert p.position(eye,view,None,.07,True) is None
    assert eye.gaps==0 and eye.anchor is eye.previous is None
    assert p.position(eye,dict(view,stamp=.09,ball=[1.,3.,20.]),None,.10,True) is None


def test_packet_replay_rejects_the_old_history():
    i = 0
    r, = s.pair.read(p.folder('1813',i)/'active-0.json.gz')
    assert s.verify_packets(r)['rejected']
    with pytest.raises(AssertionError):
        s.verify_packets(r,False)


def test_unchanged_and_changed_histories_both_present():
    data = s.pair.read(p.ROOT/'results.json.gz')
    assert len(data['holds'])==4 and not any(x['rejected'] for x in data['holds'])
    assert [(r['panel'],r['i']) for r in data['rows'] if r['proof']]==p.rows()
    assert s.summarize(data['rows'])==data['stats']
    assert len(p.rows())==21 and len(data['rows'])==68
