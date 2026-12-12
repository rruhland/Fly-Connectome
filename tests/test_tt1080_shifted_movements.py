from pathlib import Path

import numpy as np

from scripts.experimental import tt1083_launch_coverage as C
from scripts.experimental.tt4_transfer_trial import _hash, _read

A,L,P = C.A,C.L,C.P


def verified(module):
    s = _read(module.ROOT/'summary.json')
    assert s['protocol']==_hash(module.PLAN)
    assert all(_hash(Path(k))==v for k,v in _read(module.PLAN)['pins'].items())
    return s


def test_replaced_cut_and_reward_audit():
    before,after = verified(A),verified(L)
    assert not before['advance'] and before['data']==_hash(A.DATA)
    assert after['advance'] and after['cut']==_hash(L.CASE)
    d = L.data()
    with np.load(A.DATA) as first:
        mismatch = first['center'][:,0]!=first['paid']
        assert first['index'][mismatch].tolist()==[L.INDEX]
        for k in ('screen','center'):
            np.testing.assert_array_equal(first[k][~mismatch],d[k][~mismatch])
    np.testing.assert_array_equal(d['center'][:,0],d['paid'])
    assert d['screen'].shape==(30,53,49) and d['screen'].size==after['labels']
    mid = np.flatnonzero(np.all(d['xy']==0.,axis=1)).item()
    pred,y = d['screen'][:,:,mid],d['center']
    assert int((~y[:,0]&y.any(1)).sum())==after['center_rescues']==7
    audit = d['audit']
    for i,j,k,ok in audit:
        assert k!=mid and ok and d['screen'][d['index']==i,j,k].item()
    assert ((pred==y).sum()+len(audit))/(pred.size+len(audit))==after['agreement']
    assert not np.any(pred&~y) and after['precision']==1.
    np.testing.assert_allclose(d['coeff'][:,1:27],-d['coeff'][:,27:])


def test_direct_policy_and_launch_exclusion():
    s = verified(P)
    assert _hash(P.MODEL)==s['model'] and _hash(P.OUT)==s['evaluation']
    d = L.data()
    models,half = P.policies(d)
    with np.load(P.MODEL) as saved, np.load(P.OUT) as out:
        assert not set(out['train_launch'])&set(out['test_launch'])
        np.testing.assert_allclose(saved['policy'],models()[0],atol=1e-12)
        np.testing.assert_array_equal(half,out['half'])
        for role,keys,source in [('train',[k for k,_ in A.featuresources()],A.T),
                                 ('test',P.testdata()[0],A.B)]:
            packets = A.games(source)
            for j,i in enumerate(out[role+'_index']):
                packet = packets[keys[i]]
                model = models(d['launch'][j])[0] if role=='train' else saved['policy']
                # The readout requires only the anticipated contact and the
                # differential basis, all derived from a public packet.
                reduced = {k:packet[k] for k in ('x','z','effect','basis')}
                coeff,_ = P.response(reduced,model)
                np.testing.assert_allclose(coeff,out[role+'_coeff'][j,1],atol=1e-11)
                edit = np.einsum('i,ijk->jk',coeff,packet['basis'])
                assert np.max(abs(edit))<=.680000001 and np.linalg.norm(coeff)<=2.650000001
            r = s['launch_held' if role=='train' else 'transfer']
            y,paid = out[role+'_legal'],out[role+'_paid'][:,None]
            assert np.array_equal(y[:,0],paid[:,0])
            assert y.sum(0).tolist()==r['wins']
            assert (y&~paid).sum(0).tolist()==r['gains']
            assert (~y&paid).sum(0).tolist()==r['losses']
            assert out[role+'_screen'].sum((0,2)).tolist()==r['capture']
    assert s['combined']==[31,36,35,32,36,34,26]
    assert s['launch_held']['pass_cohort'] and not s['transfer']['pass_cohort']
    assert not s['advance']


def test_nested_launch_subsets():
    s = verified(C)
    assert s['data']==_hash(C.OUT)
    with np.load(C.OUT) as d,np.load(P.OUT) as source:
        assert d['legal'].shape==(30,2,C.REPS,len(C.SIZES))
        np.testing.assert_array_equal(d['training'],C.subsets(d['launch']))
        assert not np.any(d['training']==d['launch'][:,None,None])
        np.testing.assert_array_equal(d['legal'][:,:,:,-1],
                                      np.repeat(source['train_legal'][:,[2,1],None],C.REPS,2))
        assert s['curves']==C.conclude(d['legal'],d['paid'],d['sq'])


def test_teacher_timing_and_projection():
    from scripts.experimental import tt1084_teacher_timing as T
    s = verified(T)
    assert s['data']==_hash(T.OUT)
    with np.load(T.OUT) as data:
        y = data['legal']
        assert y.sum(0).tolist()==s['wins']==[0,10,5,6,6,7,10]
        assert data['screen'].sum((0,2)).tolist()==s['capture']
        assert data['index'][~data['covered']].tolist()==s['uncovered']==[10,14,29]
        assert y[~data['covered']].sum(0).tolist()==s['uncovered_wins']==[0,3,3,0,0,0,3]
    before,after = np.random.default_rng(1084).normal(size=(2,32,5))
    basis = np.random.default_rng(1084).normal(size=(5,10,5))
    z = T.decompose(before,after,basis)
    np.testing.assert_allclose(z[2]+z[3]-z[0],z[1])
    np.testing.assert_allclose(z[5]+z[2]-z[0],z[6])
    np.testing.assert_allclose(basis.reshape(5,-1)@(z[4]-z[5])[4:14].ravel(),0.,atol=1e-12)
