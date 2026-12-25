import json
from scripts.continual import stroke_space as run


def test_motion_interventions():
    seq = run.patterns()
    assert len(seq)==13
    for name,v in seq.items():
        assert len(v)==26 and max(map(abs,v))<=8
        if name.startswith('smooth'):
            assert max(abs(a-b) for a,b in zip([0]+v,v))<=8
    assert seq['hold0']==[-8]*26


def test_opportunity_is_one_joint_witness():
    d = json.loads((run.ROOT/'results.json').read_text())
    assert len({r['seed'] for r in d['rows']})==32
    assert run.grade(d['rows'])=={k:d[k] for k in ('all','levels')}
    assert d['all']['live']==26
    assert d['all']['pulse']['any']['kept']==11
    for r in d['rows']:
        assert len(r['choices']) in (0,13)
        for v in r['choices'].values():
            if v['second']:
                assert v['active']==(v['speed']>50 and v['rise']>=45)
