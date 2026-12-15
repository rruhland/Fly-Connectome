import numpy as np
from scripts.continual import handle as h


def test_handles_empty_or_unobserved():
    assert h.describe(np.zeros((288,384,3),np.uint8))==[None]*3
    assert h.recall([],[-.5,.1,.8],0)=='reset'
    assert h.recall([([.1,.2,.3],.12)],[None,.1,.1],0)=='reset'


def test_table_and_drop_replay():
    d = h._read(h.ROOT/'results.json')
    assert all(h.digest(p)==k for p,k in d['pins'].items())
    samples,traces,photos = h.images(set())
    for name,schedule in h.experiment.SCHEDULES.items():
        stream = [photos[a,i][schedule[i]] for a,i in h.prior.ORDER]
        for role in h.ROLES:
            history,_ = h.play(role,stream,samples,traces)
            assert history==d['scenarios'][name][role]['history']
        assert not d['scenarios'][name]['warm']['wrong']
    inputs = []
    for i in range(4):
        with np.load(h.drops.ROOT/f'first-{i}.npz') as f:
            inputs.append(h.describe(f['rgb']))
    assert h.probe(samples,inputs,stream)==d['actions']
    assert not d['matched'] and d['flights'] is None
