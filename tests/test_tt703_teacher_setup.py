import numpy as np

from scripts.experimental import tt703_report as R, tt703_signed as W


def test_tape_expires_after_issued_controls():
    tape = R.T.Tape([[.1,.2]])
    args = (None,)*7+([.3,.4],None)
    np.testing.assert_array_equal(tape(*args),[.1,.2])
    np.testing.assert_array_equal(tape(*args),[.3,.4])


def test_matched_counts_retain_missing_offers():
    def row(stock,coach):
        return dict(stock=dict(paid=stock,legal=True,offered=True),
                    coach=dict(paid=coach,legal=True,offered=coach is not None))
    rows = [row(False,True),row(True,True),row(True,True),row(True,False)]*2
    rows[-1] = row(True,None)
    z = R.paired(rows)
    assert (z["gain"],z["loss"],z["net"])==(2,2,0)
    assert W.changed(rows[-1]) and not W.changed(rows[1])
    assert z["improved"]==z["worse"]==0
    assert not z["advance"]


def test_placement_excludes_opening_feed():
    c = R.T.check()["cases"][2]
    v = R._read(R.T.file(c,0))
    assert c["leg"]==0
    landings = [e["location"][:2] for e in v["events"] if e["kind"]=="legal_return" and e["side"]==1]
    assert landings[0]!=landings[1]
    assert R.measure(v,c)["landing"]==landings[1]
