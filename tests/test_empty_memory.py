import numpy as np
from scripts.continual import empty_memory as learn, empty_memory_score as score


def test_support_requires_an_original_edge_and_current_occupancy():
    empty=np.full((144,180,3),145,dtype=np.uint8)
    def image(y):
        view=empty.copy()
        view[:y,54:72]=80
        return view
    origin=learn.Support(empty,image(60),90,60,20,-1)
    assert origin.valid and origin.origin==60
    assert origin.locate(image(72),1.5)==72
    assert origin.locate(empty,1.5) is None
    absent=learn.Support(empty,empty,90,60,20,-1)
    assert not absent.valid
    assert absent.locate(image(72),1.5) is None


def test_all_visual_decisions_including_displacements():
    rows=[r for i in range(4) for r in score.audit.load(score.ROOT/f'views-{i}.json.gz', set())['rows']]
    d=score.audit.load(score.ROOT/'results.json',set())
    assert len(rows)==84
    for f in ('at','checked'):
        assert score.score(rows,f)==d[f]
        assert not d[f]['passed'] and len(d[f]['lost'])==4 and len(d[f]['new'])==2
    assert score.diagnose(set())==d['room']
    assert sum(x['missing_left'] for x in d['room'])==sum(x['candidates'] for x in d['room'])==54
    assert sum(x['broken'] for x in d['room'])==0
