from pathlib import Path

import numpy as np
from scripts.experimental import tt1397_block_witness as W
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_same_gate_and_different_launches():
    prior,fixed = [_read(m.PLAN) for m in (W.H,W.F)]
    for key in ('start','deck','indices','fixed','method','gate'):
        assert prior[key]==fixed[key]
    assert all(_hash(Path(f))==h for f,h in fixed['pins'].items())
    old = {r['launch'] for r in _read(W.H.A.D.ROOT/'summary.json')['rows']}
    assert old.isdisjoint(fixed['deck']['assessment'][i]['id'] for i in fixed['indices'])
    model = _read(W.H.A.PLAN)['model']
    np.testing.assert_allclose(W.H.A.policies(model,[0.]*6)[2],fixed['fixed'])


def test_all_scored_and_replayed():
    report = _read(W.ROOT/'summary.json')
    assert all(_hash(Path(f))==h for f,h in report['pins'].items())
    for role in W.ROLES:
        result = report['results'][role]
        receipts = _read(W.ROOT/f'{role}.json')['points']
        assert sum(p['steps'] for p in receipts)==result['commands']
        scores = []
        records = iter(receipts)
        for i,g,f in W.roster(role):
            pts = g['points']
            assert pts[-1]['reason']=='arm_fault'
            assert not any(p['reason']=='arm_fault' for p in pts[:-1])
            count = 0
            for p in pts:
                v = next(records)
                assert v['source']==_hash(f) and v['steps']==len(p['actions'])
                assert v['events']==W.W.digest_json(p['events'])
                assert v['placements']==W.W.digest_json(p['placements'])
                count += sum(c['legal'] for c in p['credit'])
                assert v['count']['closing']==count
            scores.append(count)
        assert next(records,None) is None
        assert scores==result['stats']['scores']
    first = [r['first'] for r in report['rows'] if r['first']]
    assert len(first)==7 and all(r['same'] for r in first)
    assert sum(int(r['fixed'])-int(r['prior']) for r in first)==report['net']==2
    assert report['passed']
