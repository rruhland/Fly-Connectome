import json
import subprocess
import numpy as np
from scripts.continual import early_request_score as trial


def test_anticipated_contact_uses_no_future_sample():
    code = """
    const {estimate}=require('./scripts/continual/early_request.cjs');
    const e={last:{time:.7,incoming:-1.8},slope:()=>0,count:0};
    console.log(JSON.stringify([estimate(e,.66,.5),estimate(e,.66,.8),
      estimate({...e,count:1},.66,.5),estimate(e,1.2,.5),estimate({...e,last:null},.6,.5)]));
    """
    a,b,*rejected = json.loads(subprocess.check_output(['node','-e',code],text=True))
    assert a['at']==.66 and a['time']<b['time'] and a['effort']>b['effort']
    np.testing.assert_allclose([a['rise'],b['rise']],[.9,1.44])
    assert rejected==[None,None,None]


def test_same_first_offer_and_held_permissions():
    for g in range(4):
        rows = trial.sim.play.read(trial.run.path(g))
        a,b = [r for r in rows if not r['offer']]
        assert a['trace']==b['trace']
        for r in rows:
            if r['level'] is None:
                assert trial.inputs(r) is None
                assert not any(t['obs']['allowed'] or t['readout'] for t in r['trace'])


def test_learning_and_motion_are_separate():
    d = json.loads((trial.ROOT/'results.json').read_text())
    assert trial.screen(d)==d['screen']
    assert d['screen']['learning'] and not d['screen']['local_motion'] and not d['passed']
    scores = d['statistics']
    assert scores['early']['0.61']['second']==4 and scores['static']['0.61']['second']==2
    assert all(scores[k]['0.53']['second']==0 for k in trial.ALL)
