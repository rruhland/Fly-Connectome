from copy import deepcopy
import gzip
import json

import numpy as np
import pytest

from scripts.continual import pitch_stream as stream, local_pitch as run, ready_feedback_score as export


def examples():
    with gzip.open(run.ROOT/'local/part-0.json.gz') as f:
        return [export.convert(v) for v in json.load(f)[:2]]


def test_restart_keeps_body_and_actual_receipts():
    a,b = examples()
    s = stream.Session()
    first = s.replay(a)
    restart = stream.Session(json.loads(json.dumps(s.arm.save())))
    left,right = s.replay(b),restart.replay(b)
    assert left==right and s.arm.save()==restart.arm.save()
    assert len(first['proposals'])>18
    assert first['body']!=left['body']
    assert first==stream.Session(learn=False).replay(a)
    with pytest.raises(ValueError):
        restart.replay(a)


def test_early_reads_ignore_future_marks_and_command():
    a,_ = examples()
    base = stream.Session().replay(a)
    early = next(q for q in a['exchanges'] if q['sampled']==a['active'])
    early['issued'][1] += float(np.deg2rad(stream.STEP))
    after = next(q for q in a['exchanges'] if q['sampled']>a['active'])
    after['ref'] = early['issued']
    for row,m in zip(a['samples'],a['marks'],strict=True):
        if row['sampled']>a['active']+.2:
            m[1] = None
    altered = stream.Session().replay(a)
    x,y = [r['proposals'][0] for r in (base,altered)]
    assert x['ms']==y['ms']==0 and x['delta']==y['delta'] and x['issued']!=y['issued']
    assert len(altered['proposals'])<len(base['proposals'])


def test_bad_attempt_never_updates_session():
    a,b = examples()
    s = stream.Session()
    s.replay(a)
    before = s.arm.save(),s.end
    for defect in ('stamp','reference','activation','missing','cadence','demo'):
        bad = deepcopy(b)
        if defect=='stamp':
            bad['samples'][-1]['stamp'] = bad['samples'][-1]['sampled']+.01
        elif defect=='reference':
            bad['exchanges'][-1]['ref'][1] += .2
        elif defect=='activation':
            bad['active'] += .001
        elif defect=='cadence':
            bad['exchanges'][-1]['sampled'] += .060
        elif defect=='missing':
            del bad['onset']
        else:
            bad['summary']['demo'] = True
        with pytest.raises(ValueError):
            s.replay(bad)
        assert (s.arm.save(),s.end)==before
    assert not s.replay(dict(b,active=None))['proposals']
    assert (s.arm.save(),s.end)==before


def test_observation_waits_for_receipt():
    session = stream.Session()
    t = stream.Attempt(session.model,session.motor,[.4]*3,.04)
    q = [0.]*5
    with pytest.raises(ValueError):
        t.receipt(q)
    assert t.observe(1.,q,q,[],activated=False) is None
    with pytest.raises(ValueError):
        t.observe(1.03,q,q,[],activated=True)
    assert not t.tape
    t.receipt(q)
    with pytest.raises(ValueError):
        t.observe(1.03,q,q,[(1.05,1.02,None,None,False)],activated=True)
