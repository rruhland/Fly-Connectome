import numpy as np
from scripts.continual import mapping_games_score as study


def test_only_selected_opening_changes_future_decisions():
    with np.load(study.DATA) as f:
        banks = {'six':f['six']}
        views = f['images'][0,:,1]
        readings = f['table'][0,:,:,3]
    def run(data):
        return study.play('continue',banks,views,lambda i,a:data[i,a])
    a,p = run(readings)
    data = readings.copy()
    for i,row in enumerate(a):
        data[i,~np.isin(np.arange(5),row)] = .24
    b,q = run(data)
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(p,q)
    late = readings.copy()
    late[-1] = .24
    np.testing.assert_array_equal(a,run(late)[0])
    def forbidden(*args):
        raise AssertionError('frozen rule accessed an outcome')
    _,end = study.play('six',banks,views,forbidden)
    np.testing.assert_array_equal(end,banks['six'])


def test_catalog_scores_and_control_reproduction():
    r = study.report()
    assert r==study._read(study.ROOT/'results.json')
    assert r['transfer'] and not r['online']
    assert sum(r['commands'])==9398
    for roster in r['results']:
        for panel in roster['panels']:
            for v in panel.values():
                assert v['openings']+v['immediate']==16
                assert v['openings']==panel['zero']['openings']+v['gains']-v['losses']
