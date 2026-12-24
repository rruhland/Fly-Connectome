from hashlib import sha256
import json
import numpy as np
from scripts.continual import clock_replication_score as study

run=study.study


def test_observed_history_has_no_future_inputs():
    history=run.sim.play.read(run.CAL)
    predictions=run.infer([{k:r[k] for k in ('q','side','wrist')} for r in history['records'][:6]])
    for a,b in zip(predictions,history['predictions'][:6],strict=True):
        np.testing.assert_allclose(a['continued'],b['continued'],rtol=0,atol=1.e-10)
        assert a['carry']==a['frozen']
    assert abs(predictions[0]['carry']-predictions[0]['local'])<1.e-10
    assert abs(predictions[2]['carry']-predictions[2]['local'])>1


def test_matching_host_sensor_and_first_offers():
    seeds=set()
    for g in run.SETTINGS:
        with run.view(g):
            keys=list(run.cases(g))
            for key,level,angle,j in keys:
                _,sensor=run.sim.motor.long_offer.study.old.rig_for(key['mode'],key['flex'])
                assert np.isclose(sensor.age*1000,run.AGES[g]) and max(sensor.exposure(0))<0
                assert key['seed'] not in seeds
                seeds.add(key['seed'])
                assert (level is None)==(j==3)
            assert {k['sign'] for k,*_ in keys[:3]}=={-1,0,1}
            assert {angle for _,_,angle,j in keys[:3]}=={-2.5,0,2.5}
    assert seeds==set(range(84501,84517))


def test_scored_history():
    d=json.loads(study.RESULT.read_text())
    assert all(sha256(run.Path(k).read_bytes()).hexdigest()==v for k,v in d['hashes'].items())
    assert study.check_history(run.sim.play.read(run.CAL))==d['errors']
    for role in run.ROLES:
        assert len(d['groups'][role])==12 and len(d['waits'][role])==4
        assert [r['gate'] for r in d['groups'][role]]==[r['gate'] for r in d['groups']['body']]
    assert all(v==d[k] for k,v in study.grade(d['groups'],d['waits'],d['errors']['release']).items())
