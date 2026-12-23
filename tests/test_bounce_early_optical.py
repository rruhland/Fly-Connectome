"""A small observed departure is not sufficient by itself to start an action."""
import numpy as np
import pytest

from scripts.continual.bounce_early_optical import EarlyOptical
from scripts.continual.bounce_measured import GuardedGap


def trial(factory=EarlyOptical,*,movement=0,wrist_delay=.009,repeat=False,
          radius=17.,missing=False,**options):
    times = []
    blade = np.array([220.,335.,70.])
    state = factory(blade,timing=times,enabled=False,**options)
    band = np.random.default_rng(86).integers(0,256,(390,470),dtype=np.uint8)
    for i in range(8):
        t = i*.048
        changed = i==7
        times.append(times[-1] if changed and repeat else [t-wrist_delay,t-wrist_delay+.004])
        wrist = [310.,60.+(4. if changed else 0.),24.]
        mark = [220.,190.+(9. if changed else 0.),radius if changed else 20.]
        if movement is not None:
            state.frame = t,np.roll(band,movement if changed else 0,axis=0),np.eye(2,3)
        h = state.observe(t,None if changed and missing else mark,wrist,blade[:2])
    return state,h


def test_only_accept_measured_height_with_saved_hand_evidence():
    baseline,_ = trial(GuardedGap)
    assert not baseline.released
    detected,z = trial()
    assert detected.released and detected.cue=="optical"
    assert z==pytest.approx((335.-199.)*.020/20.-.026)
    replay,value = trial(movement=None,replay=detected.events,checks=detected.checks,
                          edges=detected.edges,observations=detected.observations,gaps=detected.gaps)
    assert replay.released and value==z
    replay.verify()


@pytest.mark.parametrize("change",[dict(movement=None),dict(movement=9),
                                  dict(wrist_delay=.029),dict(repeat=True),
                                  dict(radius=20.),dict(missing=True)])
def test_reject_missing_or_inconsistent_motion(change):
    state,_ = trial(**change)
    assert not state.released


def test_compact_ablation_is_distinct_from_using_any_separated_pair():
    assert trial(mode="pair",radius=20.)[0].released
    assert not trial(mode="compact",radius=20.)[0].released


@pytest.mark.parametrize("blank,move,repeat",[(True,0,False),(False,0,False),
                                              (True,20,False),(False,0,True)])
def test_post_hold_wrist_evidence_does_not_fill_blank_or_keep_pixels(blank,move,repeat):
    import json
    from scripts.bouncing.desk import DeskFrames
    from scripts.bouncing.profile_comparison import ProfileComparison
    blade = np.array([220.,335.,70.])
    frames = DeskFrames(blade,0.)
    audit = frames.profile_comparison = ProfileComparison(blade,False,grip=True)
    gray = np.random.default_rng(7).integers(0,256,(390,470),dtype=np.uint8)
    color = np.repeat(gray[:,:,None],3,axis=2)
    held = [220.,190.,20.]
    wrist = np.array([310.,60.,24.])
    audit.append((1.,gray,np.eye(3)),color,color,[1.,1.],blade[:2],(held,wrist),None)
    t = 1.05
    clock = 1. if repeat else t
    rest = 1.,*held,blade[1],wrist
    pair = None if blank else [220.,194.,20.],wrist+[0.,24.,0.]
    audit.append((t,np.roll(gray,move,axis=0),np.eye(3)),color,color,[clock,clock],
                 blade[:2],pair,rest)
    assert not audit.witnesses
    record = {}
    frames.save_context(record)
    assert not audit.locked and not audit.recent and not audit.anchors and not audit.locked_anchors
    assert not frames.track.released
    if repeat:
        assert "wrist_witnesses" not in record
    else:
        row, = json.loads(json.dumps(record,allow_nan=False))["wrist_witnesses"]
        assert row["wrist_down"]==1.
        assert row["table_down"]==(None if blank else .2)
        assert row["fingers"]==("attached" if move else "separate")
        assert bool(row["veto"])==bool(move)
