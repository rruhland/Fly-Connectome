"""CL1814. Only the previous history supplies experiences to an acting learner."""
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import rate_message_score as score
from scripts.continual.rate_message_score import motor, study, pair, src, ROOT


def test_absent_effect_ignores_unconfirmed_evidence():
    x = motor.summarize([{'choice':{'ratio':.1},'effect':{'n':0,'ratio':None}}],[])
    np.testing.assert_array_equal(x,np.zeros(4))


def test_signed_message_and_delivery_disagreement(monkeypatch):
    frames = [dict(choice=dict(ratio=.81,originalH=3-i),effect=dict(n=1,ratio=.81),
                   issued=[0,i*8,i*8,i*8,0],encoder=[i*4*motor.STEP]*3) for i in range(4)]
    frames[2]['choice']['ratio'] = .2
    monkeypatch.setattr(motor.sight,'read',lambda d:[{'rise_mm':200.},None])
    np.testing.assert_allclose(motor.summarize(frames,[]),[1.,-1.,0.,1.])


def test_nearest_ties_and_copy():
    h = motor.History()
    a,b = np.zeros(3),np.ones(3)
    z = np.zeros(4)
    np.testing.assert_array_equal(h.message('constant',b,a,z+3),z)
    for j,k in enumerate((a,a,b)):
        h.trials.append(motor.Experience(motor.key(k,a),z+j))
    x = h.message('retrieve',a,a,z)
    np.testing.assert_array_equal(x,z+1)
    x[:]=40
    np.testing.assert_array_equal(h.message('retrieve',a,a,z),z+1)
    np.testing.assert_array_equal(h.message('recent',a,a,z),z+2)
    np.testing.assert_array_equal(h.message('reset',a,a,z),z)
    with pytest.raises(ValueError):
        h.message('truth',a,a,z)


def test_scope_and_saturation():
    b = motor.basis([{'choice':{'originalH':v}} for v in (-400,2,400)])
    out = motor.apply(np.zeros((3,33)),b,np.array([[40.]*8,[-40.]*8]))
    assert np.all(out[:,[0,2]]==0)
    np.testing.assert_array_equal(out[:,1,2::11],[[7.]*3,[-7.]*3])
    assert not np.delete(out,[2,13,24],axis=2).any()
    with pytest.raises(ValueError):
        motor.key([np.nan]*3,[0]*3)


def test_recompute_every_decision_from_own_earlier_experience():
    w,mean = study.load()
    for g in range(9):
        h = {k:motor.History() for k in study.ROLES}
        for row in pair.read(ROOT/f'check-{g}.json.gz')['rows']:
            i = row['i']
            ref, = pair.read(study.path(i,'base'))
            use = study.design(i,h,{k:ref[k] for k in ('prefix','local_body')},w,mean)
            replay = {}
            for name,d in use.items():
                owner = d['use']
                if owner not in replay:
                    replay[owner], = pair.read(study.path(i,owner))
                if i>=48:
                    assert not any(t['started'] for t in replay[owner]['trace'])
                elif i%6==0:
                    assert d['use']=='base' and row[name]==row['active']
                if i<48:
                    assert row['messages'][name]==d
            study.teach(h,use,replay)


def test_paired_statistics():
    d = pair.read(ROOT/'results.json.gz')
    assert src.pins(list(map(Path,d['pins'])))==d['pins']
    rows = [r for g in range(8) for r in pair.read(ROOT/f'check-{g}.json.gz')['rows']]
    assert score.base.summary(rows,score.ROLES)==d['stats']
    for k in study.ROLES:
        assert score.base.difference(rows,k,'active')==d['diff'][k]
