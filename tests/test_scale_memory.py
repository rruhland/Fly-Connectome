import numpy as np
from scripts.continual import scale_memory_score as score,single_scale as single


def test_unplayed_sensor_and_score_changes_are_invisible():
    a,s,*_ = score.load()
    ix = np.arange(61)
    launch = a['launch'][ix]
    block = score.blocks(launch)
    g = np.array([1,2,1])[block]
    def play():
        return score.play('carry',ix,launch,a['outcome'],s,g,block)
    original = play()
    action = np.array(original['actions'])
    take = np.zeros(a['outcome'].shape[:3],bool)
    take[ix,g,action] = True
    for k in s:
        s[k][~take] = 0
    assert play()==original
    # The final probe column grades an unplayed action and may legitimately change.
    a['outcome'][~take] = False
    altered = play()
    for k in ('legal','stable','actions','blocks'):
        assert altered[k]==original[k]
    np.testing.assert_array_equal(np.array(altered['probe'])[:,:3],np.array(original['probe'])[:,:3])
    s['varied'][ix[20],g[20],action[20]] = [0.,1.,0.]
    assert play()['actions'][:21]==original['actions'][:21]


def test_repeated_panel_and_simple_controls():
    r = score.report()
    assert not r['advance']
    for p in r['groups']:
        assert p['fixed'] and p['sham'] and not p['simple']
        for s in p['streams'][:2]:
            for b in s['carry']['blocks']:
                assert b['all'][3]==b['all'][0]-1
                assert b['first'][3]==0


def test_continuous_grid_and_swapped_destinations():
    assert not np.any(np.isclose(single.GRID[:,None],[.75,1.25]))
    a,b = single.report()['rows']
    assert a['src']==b['dest'] and b['src']==a['dest']
    assert a['passed'] and not b['passed']
