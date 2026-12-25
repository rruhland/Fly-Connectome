from scripts.continual import cross_view_score as study
from scripts.continual.flight_lessons_score import load


def test_cross_view_can_teach_once_without_an_outcome():
    m = study.run.Memory('chain')
    m.update(m.read([],7.),{'adjusted':1.},[.25])
    new = m.read([dict(side=None,wrist=2.)],7.)
    assert new['estimate']==2.75
    m.update(new,{'adjusted':None},[])
    edge = dict(side=None,wrist=None)
    pair = [edge,dict(side=-2.,wrist=None)]
    bridge = m.read(pair,7.)
    assert bridge==dict(estimate=.75,method='bridge_side',source=1)
    m.update(bridge,{'adjusted':None},[])
    assert m.read([edge,edge,dict(side=None,wrist=0.)],7.)['method']=='fixed'
    assert m.read([edge,dict(side=None,wrist=.3),edge],7.)['method']=='fixed'


def test_cross_view_regrade():
    d = load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.grade(d['groups'],d['waits'],d['holds']).items())
    assert all(r['drift'] is None for v in d['waits'].values() for r in v)
    for r in d['groups']['chain']:
        source = r['cue']['source']
        assert source is None or source<r['offer']
