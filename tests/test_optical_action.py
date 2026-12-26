import json
import numpy as np
import pytest
from scripts.continual import optical_action as action
from scripts.continual import optical_action_score as score


def test_observed_reversal_and_missing_camera():
    player = action.Response('carry')
    assert player.choose()==0
    player.observe(1.50)
    assert player.choose()==1 and player.count==1
    p = player.p
    player.observe(None)
    assert player.p==p and player.count==1
    for _ in range(3):
        player.observe(1.55)
    player.observe(1.9)
    assert player.choose()==0 and player.count==5
    with pytest.raises(ValueError):
        player.observe(float('nan'))


def test_actions_are_fixed_or_reversed_as_declared():
    controls = [action.Response(k) for k in action.ROLES]
    assert [p.choose() for p in controls]==[0,0,1,0]
    for r in [1.4,1.6,1.77,None,1.96]:
        for p in controls:
            p.observe(r)
        a,b,c,d = [p.choose() for p in controls]
        assert b==0 and c==1 and d==1-a
        assert len({p.p for p in controls})==1


def test_decision_uses_only_previous_measurements():
    results = json.loads((action.ROOT/'results.json').read_text())
    for name,history in results['histories'].items():
        # Each estimate is recorded on its contributing stroke for reporting.
        p = .1
        count = 0
        for r in history['rows']:
            assert np.isclose(r['probability'],p,atol=1.e-12,rtol=0)
            rule = (p>.5) != (name=='reverse' and count>0)
            assert r['selected']=={'original':0,'alternative':1}.get(name,int(rule))
            if 'ratio' in r:
                probabilities = np.array([1.-p,p])@np.array([[.85,.15],[.15,.85]])
                residual = (np.asarray(action.COEFFICIENTS)-r['ratio'])/.11
                mass = probabilities*(.01+np.exp(-residual*residual/2))
                p = mass[1]/mass.sum()
                count += 1
        assert count==history['measurements']
    assert score.passes(results['stats'],results['comparisons'])==results['passed']==False
