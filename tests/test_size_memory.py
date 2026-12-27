from dataclasses import replace

from scripts.continual import size_memory as m
from scripts.continual.size_memory_score import count, measured


def flight():
    return [m.Mark(.04*i,0,y,r) for i,(y,r) in enumerate(
        [(0,1.),(.6,1.1),(1.9,1.3),(4.,1.5)])]


def test_forecasts_are_made_before_the_observation_teaches():
    seq = flight()
    carried = m.replay([seq,seq],True)
    reset = m.replay([seq,seq],False)
    assert carried[:4]==reset[:4]
    assert [q['n'] for q in carried]==[0,0,1,2,2,2,3,4]
    assert [q['n'] for q in reset]==[0,0,1,2]*2
    assert carried[2]['checks']['true']['estimated']<carried[6]['checks']['true']['estimated']
    assert carried[3]['checks']['true']['estimated']==carried[3]['checks']['small']['estimated']


def test_size_outlier_cannot_teach_either_neighbor():
    a,b,c,d = flight()
    learner = m.Memory()
    for p,q in [(c,d),(replace(b,r=.65),c),(None,b),(b,replace(c,x=2.)),
                (c,b),(b,replace(c,t=b.t)),(replace(a,visible=False),b)]:
        learner.update(p,q)
    assert learner.n==0
    assert learner.forecast(50.)==1.


def test_missing_and_stale_marks_lost():
    _,b,c,d = flight()
    for q in (None,replace(d,t=c.t),replace(d,t=.5),replace(d,visible=False)):
        ok,_ = m.evidence(b,c,q,m.Memory())
        assert not ok
    stats = count(m.replay([flight()],True),'path')
    assert stats['authentic']==stats['first']==stats['complete']==1
    assert stats['lateral']==stats['hold']==0
    assert stats['inside']==stats['small']==1


def test_real_point_flags_and_active_clock():
    row = dict(id='51',dx_r='0',gap_r='5',ball_radius_ratio='1.',face='1',
               wrist='1',point='1',frame_ms='-44',read_ms='-5')
    a,b = measured([row,dict(row,read_ms='0',point='0'),dict(row,read_ms='150')],'desk')[0]
    assert a.y==-5. and a.visible and not a.active
    assert b.active and not b.visible


def test_late_supplement_updates_only_future_drops():
    from scripts.continual.size_memory_bias import replay
    seq = [flight(),flight()]
    base = m.replay(seq,True)
    rows,extra = replay(seq,'path',1.)
    assert extra==[1,1]
    assert rows[:4]==base[:4]
    assert rows[4]['n']==base[4]['n']+1
    changed,_ = replay(seq,'path',.9)
    assert changed[:4]==base[:4]
    assert rows[-1]['checks']['true']['estimated']>changed[-1]['checks']['true']['estimated']


def test_supplement_preserves_paths_and_challenges():
    from scripts.continual.size_memory_bias import replay
    seq = [flight(),flight()]
    seq[0][-1] = replace(seq[0][-1],y=2.)
    a,aa = replay(seq,'all',1.)
    b,bb = replay(seq,'path',1.)
    assert aa==[1,1] and bb==[0,1]
    assert count(a,'path')==count(b,'path')
    assert count(a,'held')==count(b,'held')
