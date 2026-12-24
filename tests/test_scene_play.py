from unittest.mock import patch

from scripts.continual import scene_play_score as audit
from scripts.continual.flight_lessons_score import load


def test_no_cross_room_offset_without_registration():
    m = audit.run.Memory('combined',1.)
    m.offsets.append(dict(key=1,offset=1.,raw=2.))
    with patch.object(audit.vision,'register',return_value=None):
        assert m.read(2,[8.])['estimate'] is None
    with patch.object(audit.vision,'register',return_value=dict(rotation=7.,inliers=40)):
        assert m.read(2,[8.,9.,7.])['estimate']==2.
        assert m.read(2,[])['estimate'] is None


def test_scene_assignments_and_scores():
    d = load(audit.ROOT/'results.json',set())
    for g in range(4):
        cases = list(audit.run.offers(g))
        assert cases[0][1]==cases[7][1] and cases[3][1]==cases[6][1]
        assert cases[4][1][1]!=cases[0][1][1]
        assert cases[8][0][1] is None
    assert all(len(v)==32 for v in d['groups'].values())
    assert all(len(v)==4 for v in d['waits'].values())
    for v in d['groups'].values():
        for r in v:
            assert r['cue']['matched']<=r['cue']['offsets']<=r['offer']
            assert r['cue']['arcs']<=r['offer']
    assert all(d[k]==v for k,v in audit.grade(d['groups'],d['waits'],d['holds']).items())
