import numpy as np
from scripts.continual import jaw_score as study, jaw_games_score as games
from scripts.continual.jaw_transfer import Cue, Memory, edges


def test_updates_anchor_and_outcome_sign():
    anchor = np.zeros((20,20),bool)
    assert edges(anchor) is None
    m = Memory('online',anchor)
    wins = Memory('wins',anchor)
    cue = Cue(anchor,np.ones(6)*.1,.05,.06)
    neutral = Cue(anchor,np.zeros(6),.05,.06)
    for policy in (m,wins):
        policy.observe(cue,None,True)
        assert policy.predict(cue)==.05
        policy.observe(cue,.12,False)
        assert policy.predict(neutral)==.05
    assert wins.predict(cue)==.05 and .119<m.predict(cue)<.12


def test_held_out_tools_and_nominal_probes():
    r = study.report()
    assert r['groups']==study._read(study.ROOT/'results.json')['groups']
    assert r['passed'] and all(p['excluded_late']<.04 for p in r['groups'])


def test_selected_action_and_no_counterfactual_feedback():
    anchor = np.zeros((20,20),bool)
    order = games.old.schedule()
    frames = {key:Cue(anchor,np.ones(6)*.1,.05,.06) for key in order}
    class SelectedOnly(dict):
        def __getitem__(self,k):
            assert k[1]=='right'
            return dict(launch=order.index(k[0]),legal=True,reading=.06,total=1,misses=0)
    r = games.play('carry',anchor,[],frames,frames,SelectedOnly())
    assert r['openings']==r['total']==16 and len(r['probes'])==15
