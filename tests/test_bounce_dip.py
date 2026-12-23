import json
from types import SimpleNamespace

import pytest

from scripts.bouncing.desk import DeskFrames
from scripts.bouncing.dip_audit import waiting
from scripts.bouncing.waiting import renew, save_wait


def window(case):
    frames = DeskFrames([400,380,85],0.)
    frames.use_pause()
    trial = SimpleNamespace(active=None,frames=frames,samples=[],marks=[],managed_wait=True,
                            session=SimpleNamespace(log=[dict(wrote=False)]*270))
    for i in range(1,10):
        t = i*.05
        blade = [400,380]
        mark = [400,154,25]
        wrist = [321,102,34]
        stamp = t
        if i==8 and case!="quiet":
            mark[1] += 6
            wrist[1] += 5
        if i==9:
            mark = None
            wrist = [321,121,39]
            if case=="repeat":
                stamp = .4
            if case=="both_lost":
                wrist = None
            if case=="no_blade":
                blade = None
            if case=="pan":
                blade[1] += 12
        frames.wrist_times.append(None if wrist is None else [stamp,stamp+.001])
        trial.samples.append(dict(stamp=t,sampled=t+.006))
        trial.marks.append([blade,mark,wrist])
        frames.track.observe(t,mark,wrist,blade)
    assert not frames.track.released
    return trial


@pytest.mark.parametrize("case",["gap","repeat","both_lost","no_blade","pan","quiet"])
def test_replay_untriggered_window_offline(tmp_path,case):
    t = window(case)
    locks = [[.256,True]]
    save_wait(t,locks,"Idle gap",tmp_path)
    path = tmp_path/"waiting/latest.json"
    raw = json.loads(path.read_bytes())
    assert set(raw)=={"profile","blade","locks","reason","rows"}
    result = waiting(path)
    assert result["locks"]==locks and result["triggers"]["prior"] is None
    cue = result["triggers"]["gap"]
    if case=="gap":
        assert cue==dict(sampled=.456,cue="gap")
    else:
        assert cue is None
    save_wait(t,[],"empty",tmp_path)
    t.session.log[-1] = dict(wrote=True)
    save_wait(t,locks,"wrote",tmp_path)
    assert json.loads(path.read_bytes())==raw


def test_unlocked_fall_is_separate_from_a_missed_green_prompt(tmp_path):
    t = window("quiet")
    t.frames.track.rest = None
    save_wait(t,[],"Hold",tmp_path)
    path = tmp_path/"waiting/unlocked.json"
    assert not path.exists()
    t.marks[-1][1] = [400,212,24]
    save_wait(t,[],"Hold",tmp_path)
    raw = json.loads(path.read_bytes())
    assert raw["locks"]==[] and len(raw["rows"])==9
    assert not (tmp_path/"waiting/latest.json").exists()
    t.session.log[-1] = dict(wrote=True)
    save_wait(t,[],"wrote",tmp_path)
    assert json.loads(path.read_bytes())==raw


def test_wait_rollover_preserves_recent_hold_only():
    t = window("quiet")
    assert not renew(t,.456)
    assert renew(t,.9)
    t.frames.track.rest = None
    assert not renew(t,.456)
    t.managed_wait = False
    assert renew(t,.456)
    t.managed_wait = True
    t.session.log *= 4
    assert renew(t,.456)
