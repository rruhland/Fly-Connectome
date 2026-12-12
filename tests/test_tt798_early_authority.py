import numpy as np

from scripts.experimental import tt797_setup_hazard as S, tt798_early_authority as E
from scripts.experimental.tt4_transfer_trial import _read,_hash


def test_setup_ranks_games_equally_and_omits_unanswered():
    s = _read(S.ROOT/'summary.json')
    assert s['protocol']==_hash(S.PLAN) and len(s['rows'])==830
    assert S.rank(s['rows'],'setup')==s['groups']['all']['setup']
    assert s['groups']['lateral']['setup']['mixed']==10 and not s['advance']
    rows = [dict(i=1,legal=False,v=0.),dict(i=2,legal=False,v=1.)]
    rows += [dict(i=1,legal=True,v=1.)]*10+[dict(i=2,legal=True,v=0.)]
    assert S.rank(rows,'v')['ordering']==.5


def test_early_motor_rollout_extends_original_without_changing_first_ten():
    m = E.M.Motor()
    _,g = E.F.resolve('carry',0)
    w = g['points'][0]['windows'][0]
    a,b = w['ticks'][5:7]
    drive = m.policy.read(6,b['x'])[0][6:]
    state = b['x'],b['q'],a['q'],b['ref']
    h,t,path = E.predict(m,*state,drive)
    assert path.shape==(15,5) and 4<=t<=14
    np.testing.assert_allclose(path[:11],m.predict(*state,drive[:10])[2])
    assert E.impulse(m).shape==(15,5,70)


def test_early_screen_includes_both_warnings():
    s = _read(E.ROOT/'summary.json')
    assert s['protocol']==_hash(E.PLAN) and not s['advance'] and not s['preview']
    assert E.stats(s['rows'])==s['all']
    assert all(r['early'] or r['late'] for r in s['rows'])
    assert s['all']['n']==s['all']['early']+s['all']['late']-s['all']['both']
