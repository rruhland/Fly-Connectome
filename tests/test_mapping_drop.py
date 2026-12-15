import numpy as np
from scripts.continual import mapping_drop as run, mapping_drop_score as score


def test_release_coverage_and_availability():
    r = run._read(run.ROOT/'results.json')
    assert all(run.digest(k)==h for k,h in r['pins'].items())
    assert r['passed'] and all(p['passed'] for p in r['panels'])
    assert set(row['index'] for row in r['rows'])==set(range(16))
    assert len(set(row['history'] for row in r['rows']))==16
    for panel in range(2):
        rows = [row for row in r['rows'] if row['panel']==panel]
        assert {row['history']//32 for row in rows}==set(range(8))
        assert {(row['twist'],row['physics']) for row in rows}=={
            (float(t),p) for t in run.CATALOGS[panel].TOOLS for p in range(2)}
        assert score.summary(rows)==r['panels'][panel]
    assert score.summary(r['rows'])==r['all']


def test_flight_units_and_replay_proofs():
    r = run._read(run.ROOT/'results.json')
    for i,row in enumerate(r['rows']):
        for role,v in row['trials'].items():
            d = run._read(run.ROOT/f'{i}-{role}.json.gz')
            assert score.metrics(d)==v
            assert d['proof']['blade_gripper_m']>0
            assert np.isclose(v['rise'],1000*d['proof']['impacts'][0]['rise'])
    for k,v in r['all']['stats'].items():
        assert v['rise_mm']==np.median([row['trials'][k]['rise'] for row in r['rows']])
        assert 40<v['rise_mm']<500
