from pathlib import Path
import numpy as np
from scripts.experimental import tt1404_protected_audit as U
from scripts.experimental import tt1426_ready_audit as R, tt1427_reflected_block as B
from scripts.experimental.tt4_transfer_trial import _hash,_read

A,Q = U.A,U.Q


def test_unprotected_regression_and_prior_memory():
    s = _read(Q.ROOT/'summary.json')
    assert s['net']==-3 and not s['passed']
    assert all(r['first']['same'] for r in s['rows'] if r['first'])
    assert s['results']['fixed']['stats']['zeros']==2
    e = _read(A.E.ROOT/'summary.json')
    assert e['protocol']==_hash(A.E.PLAN)
    assert all(_hash(Path(f))==h for f,h in _read(A.E.PLAN)['pins'].items())
    with np.load(A.BANK) as data:
        bank = dict(data)
    assert bank['x'].shape==(e['training'],11)
    assert e['passed']
    for r in e['rows']:
        assert r['launch'] not in r['neighbors']
        assert r['result']==(r['fixed'] if r['wins']<3 else r['prior'])
    for i,entry in enumerate(bank['x'][::103]):
        order = np.argsort((((entry-bank['x'])/bank['scale'])**2).sum(1),kind='stable')
        assert A.votes(bank,entry[:6],entry[6:])==bank['y'][order[:5]].sum()


def test_protected_public_actions_and_reissue():
    report = _read(U.ROOT/'summary.json')
    assert len(report['rows'])==3
    for r in report['rows']:
        root = U.ROOT/r['panel']
        assert r['decisions']==_hash(root/'decisions.json')
        d = _read(root/'decisions.json')
        assert d['summary']==_hash(root/'summary.json') and d['memory']==_hash(A.BANK)
        assert d['checker']==_hash(Path(U.__file__))
        s = _read(root/'summary.json')
        assert all(_hash(Path(f))==h for f,h in s['pins'].items())
        assert all(_hash(Path(f))==h for f,h in _read(A.ROOT/r['panel']/'protocol.json')['pins'].items())
        assert all((v['votes']<3)==v['used'] for v in d['table']['fixed'])
        assert not any(v['used'] for v in d['table']['prior'])
        receipts = iter(_read(root/'fixed.json')['points'])
        for f in sorted((A.ROOT/r['panel']).glob('fixed-??.json.gz')):
            g = _read(f)
            assert g['points'][-1]['reason']=='arm_fault'
            count = 0
            for pt in g['points']:
                e = next(receipts)
                assert e['events']==U.W.W.digest_json(pt['events'])
                assert e['placements']==U.W.W.digest_json(pt['placements'])
                assert e['steps']==len(pt['actions'])
                count += sum(v['legal'] for v in pt['credit'])
                assert count==e['count']['closing']
            assert count==g['returns']
        assert next(receipts,None) is None


def test_ready_signal_and_replay():
    s = _read(R.ROOT/'summary.json')
    assert s['checker']==_hash(Path(R.__file__))
    assert s['replay']==_hash(R.ROOT/'fixed.json')
    assert not R.L.cue(None,None)
    assert not R.L.cue([0.,.5,0.,0.,1.5],None)
    assert not R.L.cue([0.,.7,0.,0.,1.5],[0.]*6)
    for r in s['rows']:
        path = R.L.ROOT/("fixed-%02d.json.gz"%r['i'])
        assert _hash(path)==r['fixed']
        assert R.audit(_read(path))==r['visits']


def test_reflected_command_bounds_and_grades():
    p = _read(B.PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    s = _read(B.ROOT/'summary.json')
    assert s['protocol']==_hash(B.PLAN)
    for i,(r,z) in enumerate(zip(p['cases'],s['rows'],strict=True)):
        assert B.right(r['onset'])
        f = B.ROOT/f'case-{i:02}.json.gz'
        assert _hash(f)==z['digest']
        receipt = _read(f)
        assert z['legal'][0]==receipt['base']['legal']==r['paid']
        assert z['legal'][1:3]==[b['replay']['legal'] for b in receipt['branches']]
        assert z['legal'][3]==z['legal'][2 if z['votes']<3 else 0]
        for b in receipt['branches']:
            u = np.array(b['tape'])
            assert abs(u).max()<=.8 and not u[:,5].any()
            assert b['replay']['commands']==U.W.W.digest_json(b['tape'])
