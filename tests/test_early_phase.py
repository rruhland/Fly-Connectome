import numpy as np

from scripts.continual import early_phase_score as study


def test_revision_and_displacement():
    tape = np.random.default_rng(1002).uniform(-.2,.2,size=(46,5))
    for a in range(4):
        u = study.run.advance(tape,a,26.)
        v = tape.copy()
        v[4:] *= -1
        np.testing.assert_array_equal(study.run.advance(v,a,26.)[:4],u[:4])
        np.testing.assert_allclose(u.sum(0),tape.sum(0))
        np.testing.assert_allclose(u[22-a:46-a],tape[22:])


def test_timing_evidence_only_after_selected_action():
    obs = np.ones((4,4,4))
    obs[0,0,2] = 9
    obs[1,2,3] = 200
    game = [0,0,1,1]
    assert study.choose(game,obs,'carry')==[0,2,3,3]
    assert study.choose(game,obs,'reset')==[0,2,0,0]
    obs[1,0,1] = 99999
    assert study.choose(game,obs,'carry')==[0,2,3,3]


def test_original_and_late_comparisons():
    d = study.load(study.ROOT/'results.json',set())
    rows,signals,prior,_ = study.read(set())
    for k in ('switch','separate'):
        assert study.grade(rows,signals,prior[k],k=='switch')==d[k]
        assert d[k]['stats']['carry']['stock_loss']==0
