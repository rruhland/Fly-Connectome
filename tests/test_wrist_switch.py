import numpy as np
from scripts.continual import wrist_switch_score as score
from scripts.continual.wrist_switch import Controller,vision,tool


def test_action_precedes_writes():
    practice = tool.Practice(np.zeros((2,6)),np.zeros((2,5)))
    prior = vision.learner.Memory(practice,'edge')
    a = Controller(practice,prior,'online')
    b = Controller(practice,prior,'frozen')
    f = np.zeros(6)
    assert a.choose(.1,f)==b.choose(.1,f)==0
    for v in (a,b):
        v.write(.1,f,0,1)
    assert len(a.wrist.keys)==1 and not b.wrist.keys and not prior.keys


def test_switch_independent_of_surface():
    s = score.trial.surface
    assert [s('muted_first',i,12) for i in range(12)]==['muted']*4+['regular']*4+['muted']*4
    assert all(s('regular_first',i,13)!=s('muted_first',i,13) for i in range(13))


def test_native_and_chosen_grades():
    saved = score._read(score.ROOT/'results.json')
    d = score.report()
    for result in (d,saved):
        result.pop('score_cpu')
    assert d==saved
    assert d['combined']['n']==240 and d['combined']['changes']==108
    for r in d['records']:
        assert r['entries']['informed']['action']==score.SHIFTS.index(-score.SHIFTS[r['slot']])
    for panel in d['groups']:
        main = panel['scores']['online']
        for s in panel['scores'].values():
            assert s['legal']+s['saved']-s['lost']==main['legal']
