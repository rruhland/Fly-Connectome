import numpy as np
from scripts.continual import live_revision as live, episode_servo as servo


def new_player(n, mode):
    player = live.Player.__new__(live.Player)
    player.mode = mode
    player.gain = live.revise.Gain()
    player.entry = dict(length=n,changed=False)
    player.track = []
    player.f = np.zeros(6)
    player.commands = np.full((46,5),.1)
    player.keys = player.values = ()
    player.key = np.ones(7)
    player.evidence = None
    player.memory = live.base.Episodes('fixed')
    return player


def test_revise_only_after_short_prefix(monkeypatch):
    monkeypatch.setattr(live.revise,'change',lambda a,b:(np.ones(6),1.))
    monkeypatch.setattr(live.revise.motor,'recall',lambda *args:np.full((46,5),.25))
    for n, mode, value in [(4,'unit',.4),(5,'unit',.1),(4,'online',.1)]:
        p = new_player(n,mode)
        u = [p.command(None,None,None) for i in range(5)]
        np.testing.assert_allclose(u[:4],.1)
        np.testing.assert_allclose(u[4],value)
        assert p.entry['changed']==(value==.4)


def test_single_gain_update_on_a_long_history(monkeypatch):
    monkeypatch.setattr(live.revise,'change',lambda a,b:(np.ones(6),1.))
    monkeypatch.setattr(live.revise.cam,'measurement',lambda track:None if len(track)<10 else (9,np.ones(6)))
    p = new_player(7,'online')
    for i in range(12):
        p.command(None,None,None)
        assert p.memory.n==int(i>=9)
    assert .99<p.gain.read()<1.
    assert not p.entry['changed']


def test_body_conditioned_actions_and_success_coordinate():
    k = np.array([.1, 1., .4, 0., -3., -.2, 1.])
    demos = [servo.episode(k,won,np.full((46,5),a),np.full((46,5),a+.25*won))
             for won in (True,False) for a in (-.2,.2)]*4
    law = servo.Readout(demos,k)
    blind = servo.Readout(demos,k,True)
    assert law.step(2,np.zeros(5))[0]>.2
    assert law.step(2,np.full(5,.2))[0]>law.step(2,np.full(5,-.2))[0]+.35
    np.testing.assert_array_equal(blind.step(2,np.ones(5)),blind.step(2,np.zeros(5)))
    assert not law.step(46,np.zeros(5)).any()


def test_short_episode_padding_preserves_last_observation():
    _,q,u = servo.episode(np.ones(7),False,np.full((3,5),.1),np.full((3,5),.4))
    assert np.all(q==.1) and not u[3:].any() and np.all(u[:3]==.4)
