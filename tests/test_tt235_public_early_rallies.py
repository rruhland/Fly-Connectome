import types

import numpy as np

from scripts.experimental import tt235_public_early_rallies as m
from scripts.experimental import tt235_fixture_witness as f
from scripts.experimental.tt4_transfer_trial import _read


def test_neutral_gate_uses_commissioned_6_axes_not_3_by_6_limit_bank(monkeypatch):
    monkeypatch.setattr(m.lesson,'FullPose',lambda _:None)
    ready=np.array([-.0187,-1.745,-1.69,1.587,-.72,-.1]); a=types.SimpleNamespace(step=None)
    robot=(None,None,None,(np.ones(6),-np.ones(6),np.ones(6)),ready,None,a,0)
    old_artifact=dict(ledger=dict(ready=np.ones((3,6))))
    live=m.RegisteredRally(robot,old_artifact)
    assert live.expected.shape==(6,) and np.array_equal(live.expected,ready)
    assert m.eligible(ready,ready,live.expected)
    assert m.eligible(ready+.29,ready-.31,live.expected)
    assert not m.eligible(ready+.301,ready,live.expected)
    assert not m.eligible(ready,ready-.321,live.expected)


def test_outgoing_feed_rearms_from_current_rgb_after_an_earlier_approach(monkeypatch):
    monkeypatch.setattr(m.lesson,'FullPose',lambda _:None)
    ready=np.zeros(6); model=types.SimpleNamespace(step=None)
    g=m.RegisteredRally((None,None,None,(ready,ready,ready),ready,None,model,0),{})
    g.sensed(14,np.array([0.,.58,1.]),None)
    g.sensed(16,np.array([0.,.72,1.]),None)
    assert len(g.sequence)==1 and g.cues.feed['at']==16 and g.cues.forecast is None
    g.sensed(80,np.array([0.,.58,1.]),None)
    g.sensed(82,np.array([0.,.73,1.]),None)
    assert len(g.sequence)==2 and g.cues.feed['at']==82
    assert g.sequence[0]['retired']=='next visible outward feed'
    assert g.cues.early is None and g.cues.forecast is None


def test_use_same_12_fresh_goal_draws_from_disclosed_acquisition_disjoint_roster():
    p=_read(m.P); before=_read(m.ROOT/'protocol-v1.json'); actual=p['cards']
    assert actual==before['cards'] and p['shots']==before['shots'] and len(actual)==12
    assert p['cap']==240 and not ({c['id'] for c in actual}&set(p['excluded']))
    assert len({c['seed'] for c in actual}|{c['reply_seed'] for c in actual})==2*len(actual)
    assert all(c['opening']=='random' and c['profile']=='reach' for c in actual)


def test_all_official_full_pairs_and_actual_later_activations_are_preserved():
    p,d,s,v=map(_read,(m.P,m.O,m.S,m.V))
    assert d['complete'] and s['complete'] and s['new_full_games']==24
    assert [x['card'] for x in d['pairs']]==p['cards']
    assert [s['groups'][k]['summary']['own'] for k in ('ordinary','public')]==[87,21]
    assert s['matched']['shared']=={'opening/1_to_0':3,'opening/1_to_1':6,'opening/0_to_0':2}
    assert s['controller']['actual_setup']['later/issued']==15
    assert s['controller']['actual_setup']['later/accepted']==3
    assert len(v['native'])==8 and all(not p['proof']['clearance']['penetration_samples'] for p in v['native'])
    fixtures=_read(f.OUT)['fixtures']
    assert {(x['card']['id'],x['arm']) for x in fixtures}=={(3286,'public'),(7568,'public'),(7906,'ordinary'),(2789,'ordinary')}
    assert all(not x['proof']['clearance']['penetration_samples'] for x in fixtures)
