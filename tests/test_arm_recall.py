from copy import deepcopy
import gzip
import json
import numpy as np
import pytest
from scripts.continual import arm_recall as memory, arm_recall_action as control
from scripts.continual import arm_recall_distinct as distinct


def bank(kind='fifo'):
    return distinct.Bank(kind,json.loads(memory.motor.PRIOR.read_text())['broad'])


def test_causal_effect_and_protected_copy():
    model = bank()
    model.begin()
    model.read(np.zeros(3))
    before = model.issued(np.ones(3))['recall']
    a = deepcopy(model)
    model.read(np.ones(3))
    a.read(-np.ones(3))
    np.testing.assert_array_equal(a.pending[0],before)
    assert not np.allclose(a.copies[0].w,model.copies[0].w)
    model.end()
    saved = model.memory[0].w.copy()
    model.begin()
    model.read(np.zeros(3))
    model.issued(-np.ones(3))
    model.read(np.ones(3))
    model.end()
    np.testing.assert_array_equal(model.memory[0].w,saved)
    with pytest.raises(ValueError):
        model.end()


def test_distinct_discards_older_of_closest():
    model = bank()
    model.begin()
    x = [deepcopy(model.copies[0]) for _ in range(13)]
    for i,p in enumerate(x):
        p.w[0] = i
    x[11].w[0] = 4.1
    assert distinct.discard(x,'distinct')==4
    assert distinct.discard(x,'fifo')==0
    assert distinct.discard(x,'all') is None
    assert distinct.discard(x[:12],'distinct') is None


def test_evidence_summary_labels_and_switch_denominators():
    doc = json.loads(gzip.decompress((memory.ROOT/'results.json.gz').read_bytes()))
    assert memory.summarize(doc['rows'])==doc['summary']
    assert len(doc['rows'])==42
    for r in doc['rows']:
        np.testing.assert_allclose(np.array(r['weights']).sum(1),1)
    data = json.loads(gzip.decompress((distinct.ROOT/'results.json.gz').read_bytes()))['policies']
    for kind,d in data.items():
        assert distinct.summarize(d['rows'],d['actions'])==d['stats']
        assert d['stats']['sim_switch']['n']==8
    assert data['fifo']['stats']['sim_switch']['available']==0
    assert data['all']['stats']['sim_switch']['available']==8


def test_own_action_histories():
    data = json.loads((control.ROOT/'results.json').read_text())['results']
    for panel,d in data.items():
        assert control.summarize(d['rows'])==d['stats']
        for row in d['rows']:
            if row['context']=='desk':
                assert all('hits' not in x for x in row['values'].values())
                continue
            for v in row['values'].values():
                assert not v['abrupt']
                assert all(max(map(abs,q[-3:]))<=8 for q in v['requests'])
