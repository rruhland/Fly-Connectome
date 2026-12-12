import numpy as np
from scripts.experimental import tt744_shared_practice as A
from scripts.experimental import tt745_example_credit as E


def test_revision_uses_only_previous_five_and_changes_only_five():
    d = np.zeros((20,5))
    v = A.reflex(d,np.eye(5),A.SIGN)
    assert not v[:,:5].any() and not v[:,10:].any()
    np.testing.assert_allclose(v[:,5:10].sum(axis=1),A.SIGN)
    np.testing.assert_array_equal(A.SIGN.T@A.SIGN,8*np.eye(5))


def test_paired_weights_and_causal_issue():
    w = A.patterns()
    np.testing.assert_array_equal(w[0],np.ones(960))
    np.testing.assert_allclose(w[1:9]*w[9:],1.)
    p = A.T.Policy()
    h = next(A.T.cases('practice'))[0]
    d = A.resample(p,h,w[:2])
    np.testing.assert_allclose(d[0],p.build(h[14:25])[2],atol=1.e-11,rtol=0.)
    h[-1] = h[-2]
    c = A.resample(p,h,w[:2])
    np.testing.assert_array_equal(c[:,:10],d[:,:10])
    assert not np.array_equal(c[:,10:],d[:,10:])


def test_edits_are_sparse_and_success_can_change_credit():
    w = np.ones(30)
    w[-1] = 0.
    ix,u = E.changes(w,np.arange(30))
    assert 29 not in ix and len(set(ix))==12
    np.testing.assert_array_equal((w!=u).sum(1),np.ones(24))
    y = np.zeros((24,3))
    risk = np.ones_like(w)
    assert E.select(ix,u,y,risk)==(None,None)
    y[[1,4],1] = 1.
    y[1,0] = -1.
    assert E.select(ix,u,y,risk)==(1,1)
    risk[ix[1]] = 5.
    assert E.select(ix,u,y,risk)==(4,1)


def test_archived_protocol_and_outcomes_match_after_newline_cleanup(tmp_path):
    from hashlib import sha256
    from pathlib import Path
    from scripts.experimental import tt746_credit_transfer as X

    X.check()
    source = Path(E.__file__)
    old_source = sha256(source.read_bytes()+b'\n').hexdigest()
    pins = {source.resolve():old_source}
    for m in (E,X):
        original = m._read(m.ROOT/'original.json')
        plan = original['protocol']
        for path,digest in plan['pins'].items():
            f = Path(path)
            assert pins.get(f.resolve(),m._hash(f))==digest
        p = tmp_path/'protocol.json'
        m._write(p,plan)
        pins[m.PLAN.resolve()] = m._hash(p)
        r = m._read(m.ROOT/'summary.json')
        assert r['protocol']==m._hash(m.PLAN)
        r['protocol'] = m._hash(p)
        m._write(p,r)
        assert m._hash(p)==original['report']
        pins[(m.ROOT/'summary.json').resolve()] = m._hash(p)
