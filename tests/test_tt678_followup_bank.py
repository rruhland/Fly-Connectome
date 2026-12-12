from scripts.experimental import tt678_followup_bank as T


def test_onset_matches_camera_gate():
    assert T.onset([0.,-.55,.85,0.,-4.,0.])
    assert not T.onset([0.,-.48,.85,0.,-4.,0.])
    assert not T.onset([0.,-.55,.85,0.,2.,0.])
    assert not T.onset(None)


def test_legal_without_observed_reply_keeps_credit():
    rows = [dict(case=dict(parent=5,paid=v),history=[dict(x=[0.,0.,0.,.7])]*25,setup=None)
            for v in (False,True,True)]
    assert T.stats(rows)["lateral"]==dict(n=3,parents=1,paid=2,faults=1,setup_measured=0,setup_high=0)
