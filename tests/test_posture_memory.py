import numpy as np
from scripts.continual import posture_memory as m


def test_unplayed_records_cannot_change_agent_history():
    with np.load(m.DATA) as f:
        original = dict(f)
    for role in m.ROLES:
        selected = m.actions(original,role)
        d = {k:v.copy() for k,v in original.items()}
        mask = np.ones(len(d['index']),bool)
        mask[selected] = False
        d['win'][mask] ^= True
        d['error'][mask] = 100.
        d['stress'] ^= True
        assert selected==m.actions(d,role)


def test_one_signed_example_updates_only_eligible_models():
    with np.load(m.DATA) as f:
        args = [f[k][0] for k in ('initial','target','rate','error')]
    for role in m.ROLES:
        for won in (False,True):
            model = m.Tracker(role)
            model.update(*args,won,False)
            assert bool(model.b.any())==(role in ('carry','reset','wins' if won else 'faults'))


def test_recompute():
    assert m.report()==m.read(m.ROOT/'results.json')
