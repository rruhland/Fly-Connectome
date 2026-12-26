import json
from pathlib import Path

import numpy as np
import pytest
from scripts.continual import tilt_record as tilt


def data():
    folder = Path('artifacts/cl1300_ready_feedback/example')
    return [json.loads(f.read_bytes()) for f in sorted(folder.glob('*.json'))]


def test_reference_changes_do_not_change_lesson():
    first = [tilt.Session(),tilt.Session()]
    for row in data():
        a = first[0].replay(row)
        for e in row['exchanges']:
            for name in ('issued','q','ref'):
                e[name][1] += .5
        b = first[1].replay(row)
        assert a['state']==b['state']=='updated'
        np.testing.assert_allclose([a['prior'],a['observed']],[b['prior'],b['observed']],atol=1.e-9)


def test_missing_marks_do_not_create_memory():
    sess = tilt.Session()
    r = data()[0]
    for m in r['marks']:
        m[1] = None
    assert sess.replay(r)['state']=='no lesson'
    assert not sess.memory.entries


def test_bad_recording_cannot_mutate_memory():
    sess = tilt.Session()
    a,b = data()
    sess.replay(a)
    before = sess.memory.entries.copy()
    with pytest.raises(ValueError):
        sess.replay(a)
    b['samples'][2]['stamp'] = b['samples'][2]['sampled']+1
    with pytest.raises(ValueError):
        sess.replay(b)
    assert before==sess.memory.entries


def test_feedback_begins_after_attempt():
    a,b = data()
    sess = tilt.Session()
    assert sess.replay(dict(a,active=None))==dict(state='inactive')
    x = sess.replay(a)
    y = sess.replay(b)
    assert x['seen']==0 and x['prior']==0 and y['seen']==1
    assert y['prior']==tilt.memory.infer([(0,x['observed'])],0)[0]
