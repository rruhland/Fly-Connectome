import numpy as np
from scripts.continual import contact_band_score as s


def test_account_for_nonmonotonic_success():
    win = np.ones((1,9),bool)
    win[0,1:4] = False
    hit = np.ones_like(win)
    hit[0,1] = False
    forward = hit.copy()
    forward[0,2] = False
    r = s.grade(win,hit,forward)
    assert r['endpoints']==1 and r['robust']==0
    assert r['transitions']==[2] and r['lost']==3
    assert r['miss']==r['stalled']==r['forward_fault']==1


def test_frozen_commands_and_nominal_losses():
    d = s.report()
    assert d==s._read(s.ROOT/'results.json')
    assert d['trials']==486 and not (d['reliable'] or d['contact_loss'])
    for name in s.ROLES:
        g = d['groups']['all'][name]
        assert g['nominal']*9-g['lost']+g['gained']==sum(g['wins'])
    assert sum(d['groups']['all']['full']['wins'])==91
