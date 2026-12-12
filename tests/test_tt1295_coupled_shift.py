"""Verify shared skill checkpoints, physical receipts and paired scoring."""
from pathlib import Path
from scripts.experimental import tt1295_coupled_shift as A, tt1296_shared_revisit as R
from scripts.experimental import tt1297_height_pairs as P, tt1298_apex_check as C
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_drop_first_release():
    p = _read(A.PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    state = _read(A.END)['end']
    starts = []
    for view in p['views']:
        manifest = _read(A.ROOT/f'{view}.json')
        assert manifest['protocol']==_hash(A.PLAN)
        assert [r['score'] for r in manifest['rows']]==[31,27,1]
        for r,arm in zip(manifest['rows'],p['arms'],strict=True):
            f = A.ROOT/f'{view}-{arm}.json.gz'
            d = _read(f)
            assert _hash(f)==r['digest'] and r['arm']==arm
            assert d['protocol']==manifest['protocol']
            assert d['before']['table']==d['after']['table']==state['table']
            assert d['before']['bounce']['trials']==0
            assert d['after']['bounce']['trials']==r['updates']
            assert d['proof']['gap']==r['gap'] and r['gap']>.0025
            t = d['trial']
            assert t['view']==view and t['seed']==p['seed'] and t['physics']==p['physics']
            assert len(P.flights(d))==r['score'] and len(t['actions'])==r['ticks']==t['ticks']
            assert t['reason']==r['reason']==('drop' if arm=='nominal' else None)
            starts.append(t['events'][0])
            if arm!='nominal':
                assert d['before']==state and t['ticks']==p['cap']
                assert (arm=='frozen')==(d['before']==d['after'])
    assert all(s==starts[0] for s in starts)


def test_shared_revisit():
    p = _read(R.PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    s = _read(R.ROOT/'summary.json')
    assert s['scores']==[1,1,1,3] and s['switches']['ongoing']==[2,6]
    assert sum(r['steps'] for r in s['proofs'])==s['steps']==1081
    for i in p['indices']:
        f = R.ROOT/f'pair-{i:02}.json.gz'
        z = _read(f)
        assert z['protocol']==s['protocol']==_hash(R.PLAN)
        assert z['control']==R.digest_json(z['game'])
        assert z['game']['complete'] and z['game']['returns']==s['scores'][i]
        assert z['bounce']==_read(R.DROP)['after']['bounce']
        rows = [r for r in s['proofs'] if r['index']==i]
        assert len(rows)==len(z['game']['points'])
        assert all(r['digest']==_hash(f) for r in rows)
        assert rows[-1]['count']['reason']=='arm_fault'


def test_apex_alignment_and_outcomes():
    prior = C.compare(P.ROOT)
    assert prior==_read(C.ROOT/'diagnosis.json')
    assert not prior['matched'] and not prior['passed']
    assert all(r['launch_equal'] and r['first_flight_diff']==['gap'] for r in prior['pairs'])
    assert set(_read(C.PLAN)['seeds']).isdisjoint(_read(P.PLAN)['seeds'])
    fresh = C.compare(C.ROOT)
    assert fresh==_read(C.ROOT/'summary.json')
    assert len(fresh['pairs'])==4
