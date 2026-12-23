"""Asynchronous confirmation can only change the already-authorized opening."""
import pytest

from scripts.continual.bounce_staggered import staggered


def example():
    samples = [dict(stamp=t) for t in (.10,.16,.21)]
    wrist = [[.07,.08],[.162,.17],[.212,.218]]
    marks = [[None,[407,240,13],[298,54,23]],
             [None,[407,243,13],[299,65,20]],
             [None,[406,263,13],[303,102,12]]]
    return marks,samples,wrist


def test_offset_descent_with_blurred_wrist_and_with_missing_sightings():
    marks,samples,wrist = example()
    assert staggered(marks,samples,wrist,.222)
    marks[1][1] = None
    marks[2][2] = wrist[2] = None
    assert staggered(marks,samples,wrist,.222)


@pytest.mark.parametrize("case",["repeat","future","old","blank","reversal","drift","no_wrist",
                                "wrong_x","late_wrist","unsynced","up","bad_size"])
def test_unconfirmed_descent_keeps_standard_drive(case):
    marks,samples,wrist = example()
    now = .222
    if case=="repeat":
        wrist[1] = wrist[0]
    elif case=="future":
        wrist[2][1] = .225
    elif case=="old":
        now = .251
    elif case=="blank":
        marks[2][1] = None
    elif case=="reversal":
        marks[2][2][1] = 55
    elif case=="drift":
        marks[1][2][1] = 56
    elif case=="no_wrist":
        marks[1][2] = wrist[1] = None
    elif case=="wrong_x":
        marks[2][1][0] -= 30
    elif case=="late_wrist":
        wrist[1][1] = .23
    elif case=="unsynced":
        wrist[1] = [.125,.133]
    elif case=="up":
        marks[1][1][1] = 267
    elif case=="bad_size":
        marks[2][1][2] = 6
    assert not staggered(marks,samples,wrist,now)
