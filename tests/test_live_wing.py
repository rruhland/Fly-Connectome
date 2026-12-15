from copy import deepcopy
import pytest

from scripts.continual import live_wing_score as s


def test_prefix_proof():
    def game(role):
        return s._read(s.l.ROOT/role/'direct/fixed-00.json.gz')
    a,b = game('original'),game('nearest')
    assert s.compare(a,b)['id']==7194
    changed = deepcopy(b)
    changed['points'][0]['actions'][0][0] = 1.
    with pytest.raises(AssertionError):
        s.compare(a,changed)


def test_complete_panel():
    d = s.report()
    assert d==s._read(s.l.ROOT/'results.json')
    assert d['net']==0 and not d['advance']
    assert sum(c is not None for c in d['contrasts'])==4
    for p in d['panels'].values():
        assert p['stats']['total']==20 and p['stats']['median']==1.5
        assert p['trigger']==[0,4] and p['outcomes']['arm_fault']==12
