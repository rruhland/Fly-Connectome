from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from scripts.continual import host_delivery_score as score

study=score.study


def test_assignment_cutoff_and_cost():
    d=study.calibrate()
    assert d==json.loads(study.CAL.read_text())
    assert d['first']['n']==d['first']['fitted']==105
    assert d['later']['n']==91 and d['later']['fitted']==89
    assert d['later']['original']==72 and d['passed']
    assert np.isclose(d['cutoff_ms'],4.81)
    assert d['later']['bounds'][0]>d['later']['bounds'][1]


def test_freshness_and_same_exposure_clock():
    d=json.loads((score.ROOT/'results.json').read_text())
    assert all(sha256(Path(k).read_bytes()).hexdigest()==v for k,v in d['hashes'].items())
    for a,b in zip(d['flows']['original'],d['flows']['fitted'],strict=True):
        assert a['seed']==b['seed']
        assert all(x[0]==y[0] and y[0]<y[1]<=x[1] for x,y in zip(a['frames'],b['frames']))
    assert all(len(v)==12 for v in d['groups'].values()) and all(len(v)==6 for v in d['waits'].values())
    result=score.grade(d['groups'],d['waits'],d['holds'],d['flows'])
    assert all(d[k]==v for k,v in json.loads(json.dumps(result)).items())


def test_legacy_receiver_preserved():
    row=next(r for r in score.sim.play.read(score.run.path(0,0)) if r['role']=='play')
    assert score.packets(row,9.)==score.face_response.packets(row)
    assert score.sim.play.Images==study.Images
    with study.delivery(4.81):
        assert score.sim.play.Images!=study.Images
    assert score.sim.play.Images==study.Images
