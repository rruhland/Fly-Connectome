"""Checks for the CL1616 active shadow. No arm or camera is opened."""
import json
import sys

import numpy as np
import pytest

from scripts.continual import ready_gate as gate, ready_gate_play as play, ready_gate_score as score


def test_modules_are_scoped():
    pytest.importorskip('cv2')
    before = set(sys.modules)
    with gate.pinned() as m:
        assert m.pins==json.loads((play.ROOT/'results.json').read_bytes())['git']
        assert len(m.pins)==19 and all(k.startswith(gate.PIN+':') for k in m.pins)
        frames = m.desk.DeskFrames((310,320,75),0.)
        frames.use_pause()
        frames.use_edge(enabled=True,grip=True,reactive=True,grip7=True)
        assert type(frames.track).__name__=='GuardedGrip'
        assert 'scripts.bouncing.ready' not in set(sys.modules)-before
    assert not any(name.startswith(('scripts.bouncing.', 'scripts.continual.bounce_'))
                   for name in set(sys.modules)-before)


def test_delivery_boundaries():
    pytest.importorskip('cv2')
    with gate.pinned() as m:
        detector = gate.Shadow(m)
        for a,b in (([(.1,None)],[]),([] ,[(.1,None)])):
            with pytest.raises(ValueError,match='Unavailable'):
                detector.observe(0.,a,b)
        with pytest.raises(ValueError,match='Unordered'):
            detector.observe(0.,[],[(-.01,None),(-.01,None)])
        detector.observe(0.,[],[])
        with pytest.raises(ValueError,match='Non-increasing'):
            detector.observe(0.,[],[])
        assert len(detector.timeline)==1 and detector.frames is None


def test_acquisition_requires_three_distinct_agreeing_faces(monkeypatch):
    pytest.importorskip('cv2')
    from scripts.continual import desk_marks
    monkeypatch.setattr(desk_marks,'black_face',lambda image:(np.array([300.,320.]),np.diag([900.,6400.])))
    with gate.pinned() as m:
        detector = gate.Shadow(m,fixed=True)
        blank = np.zeros((480,640,3),np.uint8)
        detector.observe(.04,[(.02,blank)],[])
        detector.observe(.08,[(.05,blank)],[])
        assert detector.frames is None
        detector.observe(.12,[(.09,blank)],[])
        assert detector.frames.after==.12 and detector.reads==0
        detector.observe(.15,[],[])
        assert detector.reads==1 and not detector.timeline[-1]['locked']


def test_later_motion_cannot_corroborate_start():
    row = dict(seed=1,offer=0,contacts=[],trace=[dict(i=i,started=i>=1) for i in range(3)])
    history = [dict(read=0.),dict(read=1/30),dict(read=2/30,release=.05)]
    result = play.analyze(row,history)
    assert result['outcome']=='absent' and len(result['history'])==2
    history[1]['release'] = 0.
    result = play.analyze(row,history)
    assert result['outcome']=='same' and result['release']==1/30


def test_unchanged_commands_and_held_offers():
    result = score.score()
    assert result==json.loads((play.ROOT/'summary.json').read_bytes())
    combined = result['summary']['both']
    assert combined['commands']==1800
    assert combined['primary']['held']['outcomes']=={'unmatched':2,'neither':6}
    assert combined['fixed']['held']['outcomes']=={'unmatched':8}
    for mode in ('primary','fixed'):
        assert all(combined[mode][k]['n']==8 for k in ('first','second','held'))
        assert combined[mode]['held']['baseline_hits']==0
