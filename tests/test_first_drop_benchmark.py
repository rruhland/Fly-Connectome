import numpy as np
import pytest
from scripts.continual import first_drop_benchmark as b, drop_silhouette


def test_grid_is_crossed_and_pairs_releases():
    grid = b.first_cases(77)
    assert len({(c.condition()[1],tuple(c.condition()[0].items()),c.start()) for c in grid})==80
    for r in range(5):
        assert len({(c.start(),c.seed) for c in grid if c.release==r})==1
    sequence = b.switches(999)
    assert len(sequence)==30
    assert sequence[0].condition()==sequence[-3].condition()
    assert sequence[3].condition()==sequence[-6].condition()


def test_effects_require_matched_outcomes():
    cases = b.first_cases(7)
    cells = {(c.code,c.release):{'table':dict(credited=6-int(c.code[1])*4),
                                  'cold_motor':dict(credited=3)} for c in cases}
    score = b.specificity(cells,'cold_motor')
    assert score['load']==dict(mean=-4.,decreases=40,increases=0,n=40)
    assert all(r['mean']==0 for k,r in score.items() if k!='load')
    cells.popitem()
    with pytest.raises(ValueError):
        b.specificity(cells,'cold_motor')


def test_no_credit_after_missing_a_flight():
    def events(ids):
        return [{'kind':'bounce','index':i} for i in ids]
    assert b.consecutive(events([]))==0
    assert b.consecutive(events([2,3]))==0
    assert b.consecutive(events([1,2,4,5]))==2
    with pytest.raises(ValueError):
        b.consecutive(events([1,1]))


def test_no_transfer_from_shared_passive_success():
    pair = {k:dict(credited=3,invalid=False,censored=False,moved=False) for k in b.ROLES}
    assert b.summary([pair['table']])['moved']==0
    assert b.contrast([pair],'table','hold')['improved']==0


def test_visual_crossing():
    im = np.full((160,240,3),35,dtype=np.uint8)
    im[80:83] = 235
    assert drop_silhouette.ball(im) is None
    y,x = np.indices(im.shape[:2])
    im[(x-114)**2+(y-80)**2<20**2]=245
    sight = drop_silhouette.ball(im)
    assert sight is not None
    np.testing.assert_allclose(sight.center,[114,80],atol=1.)
    assert abs(sight.radius-20.)<1.


def test_first_release_is_separate_from_recall_and_practice():
    rows = [{k:dict(credited=i%3,invalid=False,censored=False,moved=True)
             for k in (*b.ROLES,'reset')} for i in range(30)]
    groups = b.learning_curve(rows)
    assert [v['roles']['table']['total'] for v in groups['new']]==[0,8,16]
    assert [v['roles']['table']['total'] for v in groups['revisit']]==[0,2,4]
    with pytest.raises(ValueError):
        b.learning_curve(rows[:-1])


def test_checked_camera_cases():
    import json
    from pathlib import Path
    from scripts.continual import drop_views
    pilot = json.loads(Path('artifacts/so101_first_drop/pilot.json').read_text())
    assert set(pilot['views'])==set(drop_views.RIGS)
    for rig, pair in pilot['views'].items():
        assert set(pair)=={'0000','1111'}
        for code,case in pair.items():
            v=case['table']
            assert v['hold']==pilot['views']['left'][code]['hold']['flights']
            assert v['pass']==(v['action_before_contact'] and v['flights']>=3
                               and v['flights']>v['hold'] and not v['invalid'])
        assert (rig in pilot['passed'])==all(row['table']['pass'] for row in pair.values())
