import numpy as np
from scripts.continual import range_score, surface_score as s, surface_repeat_score as repeat
from scripts.continual import surface_memory as policy


def test_range_and_retention_reconstruction():
    for study in (range_score,s,repeat):
        assert study.report()==study._read(study.ROOT/'results.json')


def test_information_update_predicts_signed_lag_from_past_only():
    player = policy.motor.Motor(False)
    h = s._read(s.ROOT/'live-0.json')['rows'][0]['h']
    f,x = policy.forecast(player,h)
    assert x[1,0]>0 and x[5,0]>0 and x[2,1]>0 and x[4,1]>0 and x[5,1]<0
    memory = policy.Memory()
    mean,on = memory.read()
    assert not on and not mean.any()
    delta = np.array([-.11,.08])
    for _ in range(5):
        memory.write(x,x@delta)
    mean,on = memory.read()
    assert memory.n==5 and on
    np.testing.assert_allclose(mean,delta,atol=.01,rtol=0.)


def test_single_shot_proposals_have_no_label_input():
    from scripts.experimental import tt1065_rotary_transfer as bodymap
    player = policy.motor.Motor(False)
    arm = bodymap.Arm()
    h = s._read(s.ROOT/'live-0.json')['rows'][0]['h']
    mem = s.job.Histories()
    proposals = mem.propose(player,arm,h)
    u,_,f = player.choose(h['x'],h['q'],h['ref'])
    for k in ('online','last','average','wins','faults','reset','vertical','locked'):
        np.testing.assert_array_equal(u,proposals[k][0])
    _,tapes = policy.control.tapes(player.params,f,h,arm,46)
    np.testing.assert_array_equal(tapes[1],proposals['always'][0])
    assert np.max(abs(tapes))<=.8
    assert mem.errors==[]


def test_feedback_sign_masks_actual_measurements_only():
    h = s._read(s.ROOT/'live-0.json')['rows'][0]['h']
    player = policy.motor.Motor(False)
    f,x = policy.forecast(player,h)
    mem = s.job.Histories()
    mem.update(player,h,None,False)
    assert not mem.errors
    mem.update(player,h,(10,f+x@[-.12,.11]),False)
    assert mem.models['wins'].n==0 and mem.models['faults'].n==1
    mem.update(player,h,(10,f),True)
    assert mem.models['wins'].n==mem.models['faults'].n==mem.models['last'].n==1
    assert mem.models['online'].n==len(mem.errors)==2
    assert not mem.models['last'].read()[1]
    assert mem.models['faults'].read()[1]


def test_recognize_return_without_forgetting_parameters():
    from scripts.continual import surface_switch as switch
    m = switch.Memory()
    clear = switch.Memory(True)
    design = np.zeros((6,2))
    design[5,0],design[4,1] = 8.,8.
    changed = design@[-.18,.12]
    for model in (m,clear):
        assert not model.read()[1]
        model.write(design,changed)
        assert model.read()[1]
        model.write(design,np.zeros(6))
        assert not model.read()[1]
    assert m.changed.n==1 and clear.changed.n==0


def test_switches_and_scores():
    from scripts.continual import surface_switch_score as switch
    d = switch.report()
    assert d==switch._read(switch.ROOT/'results.json')
    for k,r in d['total'].items():
        assert r['legal']==sum(d[b][k]['legal'] for b in ('initial','regular','again'))
        assert d['switches'][k]['legal']<=4
