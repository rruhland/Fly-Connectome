from pathlib import Path
import numpy as np

from scripts.experimental import tt987_switch_replay as A
from scripts.experimental import tt988_public_support as B
from scripts.experimental import tt989_calibrated_player as J
from scripts.experimental.tt4_transfer_trial import _read,_hash

M,V = A.M,A.V
T,L = M.T,M.L


def test_known_calibration_and_unseen_responses():
    z = _read(L.ROOT/'summary.json.gz')
    estimate = L.Inverse(z['train'])
    for r in z['rows']:
        np.testing.assert_allclose(estimate.estimate(r['q']),r['transfer'])
    assert z['advance'] and z['mae']['transfer']<.022
    original = z['train'][0]
    q = J.C.PulseCalibration()
    for src in (original,z['rows'][0]['q']):
        q.begin(np.zeros(6),(np.ones(6),-np.ones(6),np.ones(6)))
        for tick,x in enumerate(src):
            u = q.command(np.zeros(6),x)
            np.testing.assert_array_equal(u,L.pulse(tick))
    np.testing.assert_allclose(q.estimate,M.One(z['train']).estimate(z['rows'][0]['q']))
    assert not np.array_equal(q.estimate,np.ones(5))


def test_diagnostics_match_command_proofs():
    for m,v in [(T,V),(M,A)]:
        s = _read(m.ROOT/'summary.json')
        z = _read(v.ROOT/'summary.json')
        assert s['protocol']==_hash(m.PLAN)
        assert z['protocol']==_hash(v.PLAN)
        assert all(z['matches']) and z['nearest']>0
        for name,r in s['result'].items():
            for i,h in zip(_read(m.PLAN)['indices'],r['files'],strict=True):
                f = m.path(name,i)
                assert _hash(f)==h
                g = _read(f)
                path = v.ROOT/f'{name}-{i:02}.json'
                assert _hash(path)==z['files'][path.name]
                proofs = _read(path)['rows']
                assert sum(pt['legal'] for pt in proofs)==g['legal']
                assert all(a['events']==b['events'] and not b['clearance']['penetration_samples']
                           for a,b in zip(g['points'],proofs,strict=True))
    s = _read(M.ROOT/'summary.json')['result']
    assert s['single']['scores']==s['transfer']['scores']
    assert s['single']['total']==52 and s['unit']['total']==43


def test_familiarity_and_parity():
    for m in (B,J):
        s = _read(m.ROOT/'summary.json')
        assert s['protocol']==_hash(m.PLAN)
        assert all(_hash(Path(f))==v for f,v in _read(m.PLAN)['pins'].items())
    z = _read(B.ROOT/'summary.json')['report']['6-6']['both']
    assert (z['outside'],z['missed_outside'],z['n'])==(98,40,266)
    assert len(s['rows'])==sum(len(_read(M.path('single',i))['points']) for i in range(28,46))
