import numpy as np

from scripts.continual import (
    long_attribution as live, long_attribution_score as games,
    impulse_split as exit_test, phase_drive_probe as probe, phase_drive_score as phase,
)


def test_robust_update_is_the_original_control():
    control, player = live.method.Memory('robust'), live.Robust()
    f = np.arange(6)*.01
    design = np.arange(12).reshape(6,2)*.01
    for i,dt in enumerate((.002,-.6,.018)):
        y = f.copy()
        y[2] += dt
        control.update(f,design,y,None)
        player.write(f,design,y,bool(i%2))
        assert player.memory.n==i+1
        for a,b in zip(control.read(f,design),player.read(f,design),strict=True):
            np.testing.assert_array_equal(a,b)


def test_reissue_whole_games_and_match_replays():
    assert games.report()==live._read(live.ROOT/'results.json')


def test_impulse_components():
    d = exit_test.report()
    saved = live._read(exit_test.ROOT/'results.json')
    d.pop('cpu')
    saved.pop('cpu')
    assert d==saved


def test_pulse_matches_reference_with_clipping():
    x = np.full((12,5),.1)
    x[5,1] = .8
    limits = np.tile(np.array([.04,-1.,1.])[:,None],(1,5))
    ref = np.array([.99,.2,.3,.4,.5])
    def finish(u):
        p = ref.copy()
        for action in u[:9]:
            p = np.clip(p+action*limits[0],*limits[1:])
        return p
    pos,neg = probe.paired(x,9.15,np.ones(5),ref,limits)
    for u in (pos,neg):
        assert np.max(abs(u))<=.8
        np.testing.assert_allclose(finish(u),finish(x),atol=1.e-10,rtol=0)
    np.testing.assert_allclose(pos+neg,2*x)
    assert pos[8,-1]>neg[8,-1]


def test_phase_reissues_and_original_outcomes():
    assert phase.report()==live._read(probe.ROOT/'results.json')


def test_public_drive_learning():
    from scripts.continual import drive_prediction as model
    d = model.report()
    saved = live._read(model.ROOT/'results.json')
    saved.pop('cpu')
    d.pop('cpu')
    assert d==saved
    for rows in d['rows']:
        state = model.Readout()
        for row in rows:
            phi = np.array(row['phi'])
            pred = row['pred']
            assert state.count==row['n']
            assert state.predict(phi,pred['request'],pred['current'])==pred
            if row['speed'] is not None:
                assert row['decision']<row['read']<=row['observed']
                state.update(phi,row['speed']-pred['request'])


def test_opening_drive_controls():
    from scripts.continual import drive_intervention_score as comparison
    assert comparison.report()==live._read(comparison.ROOT/'results.json')
