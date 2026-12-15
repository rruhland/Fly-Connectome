from scripts.continual import calibration_repeat as repeat


def test_replicate_models_and_table_queries():
    d = repeat.report()
    assert d==repeat._read(repeat.ROOT/'results.json')
    first = repeat._read(repeat.PROOF)
    assert first['table_probe']==d['table_probe'] and first['samples']==d['samples']
    assert d['states']['early']==first['checkpoints'][1]
    assert d['advance'] and d['early_passed']
    assert not d['both'] and not d['adaptation']
    assert d['stats']['faults']['tens']==3
    assert d['stats']['carry']['counts']==d['stats']['early']['counts']==[12,11,12,11]


def test_held_out_profiles_angles_and_seeds():
    assert set(repeat.TOOLS).isdisjoint(repeat.base.TOOLS)
    assert all(v not in repeat.base.PHYSICS for v in repeat.PHYSICS)
    assert abs(repeat.SEED-repeat.base.SEED)>=4
