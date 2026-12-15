import numpy as np
from scripts.continual.camera_games_score import play,schedule,SCENES,OFFSETS,ROOT,digest,_read,contrast


def test_online_actor_sees_only_issued_movements():
    order = schedule(SCENES['ab'])
    nominal = np.zeros(8,bool)
    inputs = {key:[dict(key=np.ones(8,bool),base=.05)]*3 for key,_ in order}
    records = {}
    for i,(key,_) in enumerate(order):
        name = 'right' if not i else 'far_right'
        records[key,name] = dict(reading=.18,legal=False,misses=0,total=0,launch=i)
    assert len(OFFSETS)==5
    r = play('context',order,inputs,nominal,records)
    assert r['history'][0]['move']=='right' and r['history'][1]['move']=='far_right'
    assert r['zeros']==16


def test_native_catalog_and_revisit_counts():
    r = _read(ROOT/'results.json')
    assert all(digest(k)==v for k,v in r['pins'].items())
    for name,g in r['groups'].items():
        c = g['stats']['context']
        assert len(set(x['launch'] for x in c['history']))==16
        assert sum(c['blocks'])+c['zeros']==16
        assert c['total']>=c['replies']
        for k,v in g['paired'].items():
            assert contrast(c,g['stats'][k])==v
        if name in ('ab','ba'):
            assert g['holdout']['stats']['context']['contexts'] is None
