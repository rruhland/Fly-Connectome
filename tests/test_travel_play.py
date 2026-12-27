from pathlib import Path

import pytest

from scripts.continual import drive_loop as _early  # Preload the historical sensor stack.
from scripts.continual import travel_play_memory as memory, travel_play_summary as study


def test_unknown_reward_is_not_a_miss():
    m = memory.Memory()
    assert m.choose()==0 and m.observe([dict(rise_mm=1.),None]) is None
    assert m.count==[1,1]
    assert m.observe([dict(rise_mm=62.),dict(rise_mm=30.)])==30.
    assert m.choose()==1 and m.value==[35.,40.]
    assert m.observe([dict(rise_mm=75.),dict(rise_mm=60.)])==50.
    assert m.choose()==1 and m.value==[35.,45.]
    with pytest.raises(ValueError):
        m.observe([dict(rise_mm=-1.),dict(rise_mm=1.)])


def test_only_chosen_outcomes_affect_the_next_action():
    def one(x):
        return dict(arcs=[dict(rise_mm=x)]*2)
    a = [dict(prior=one(20.),active=one(40.))]*3
    assert [r['action'] for r in study.history(a,False)]==[0,1,1]
    assert [r['action'] for r in study.history(a,True)]==[0,0,0]
    b = [dict(prior=one(20.)),dict(active=one(40.)),dict(active=one(40.))]
    assert study.history(a,False)==study.history(b,False)


def test_complete_histories_and_holds():
    d = study.pair.read(study.ROOT/'results.json.gz')
    assert study.src.pins(list(map(Path,d['pins'])))==d['pins']
    for i in range(0,28,4):
        b = study.pair.read(study.ROOT/f'check-{i}.json.gz')
        assert study.src.pins(list(map(Path,b['pins'])))==b['pins']
        if i<24:
            for k in ('online','wrong'):
                assert study.history(b['rows'],k=='wrong')==d['logs'][i//4][k]
        else:
            assert all(r['level'] is None for r in b['rows'])
    t = d['stats']['all']['actors']
    assert [t[k]['hits'] for k in study.ROLES]==[31,25,30,28,29]
    assert t['online']['powers'][::4]==t['prior']['powers'][::4]
