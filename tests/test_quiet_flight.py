from copy import deepcopy

from scripts.continual import quiet_flight_score as study


def test_no_motion_or_permission_and_no_mutation():
    rows = study.sim.play.read(study.first.path(1))
    r = next(r for r in rows if r['seed']==100616 and r['role']=='nearest')
    q = r['prefix']['origin']
    frames = deepcopy(r['detections'])
    assert study.run.passive(frames,[q],q,1.) is not None
    assert frames==r['detections']
    assert study.run.passive(frames,[q,[1]*5],q,1.) is None
    assert study.run.passive(frames[:10],[q],q,1.) is None
    frames[-1]['gate']['verified'] = True
    assert study.run.passive(frames,[q],q,1.) is None


def test_passive_feedback_errors_and_negative_panel():
    d = study.load(study.ROOT/'results.json',set())
    assert d['pooled']==study.summary(sum(d['data'].values(),[]))
    assert d['pooled']['n']==13 and not d['false'] and not d['pooled']['held']
    assert d['pooled']['wins']+d['pooled']['losses']==13
