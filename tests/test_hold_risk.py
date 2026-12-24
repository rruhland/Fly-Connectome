from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from scripts.continual import hold_risk as study


def test_label_availability_and_axis_synchrony():
    rng=np.random.default_rng(818)
    u,q=rng.integers(-12,12,(2,15,3))
    x,y=study.desk(u,q)
    activation=np.repeat([51,52],7)
    a=study.probabilities((x,y),{},activation)
    q[6:]+=8
    u[6:]*=-1
    b=study.probabilities(study.desk(u,q),{},activation)
    for k in a:
        np.testing.assert_array_equal(a[k][:6],b[k][:6])
    np.testing.assert_allclose(a['cold'][0],np.tile(study.PRIOR,(3,1)))
    np.testing.assert_allclose(a['reset'][7],np.tile(study.PRIOR,(3,1)))
    np.testing.assert_array_equal(y,study.onehot(np.diff(np.vstack([q[:6],q[6:]-8]),axis=0)/8.))


def test_orientation_and_frozen_memory():
    rng=np.random.default_rng(843)
    u,q=rng.integers(-4,4,(2,12,3))
    bank=study.desk(u,q)
    query=study.desk(u+1,q)
    flipped=study.desk(-u-1,-q)
    ids=np.arange(11)
    a=study.probabilities(query,{'source':bank},ids)
    b=study.probabilities(flipped,{'source':bank},ids)
    for k in a:
        np.testing.assert_allclose(a[k],b[k][:,:,::-1])
        np.testing.assert_allclose(a[k].sum(axis=-1),1.)
    np.testing.assert_allclose(a['source'][0],a['source_frozen'][0])
    np.testing.assert_allclose(a['source'][0],a['source_broken'][0,:,::-1])


def test_public_source_and_evaluation():
    d=json.loads((study.ROOT/'results.json').read_text())
    sources,tapes,hashes=study.data()
    assert hashes==d['hashes']
    assert all(sha256(Path(k).read_bytes()).hexdigest()==v for k,v in hashes.items() if k!=study.real.base.PUBLIC)
    assert [t.index for t in tapes]==list(range(51,59))
    result=study.evaluate(sources,tapes)
    assert len(result['main']['reversals'])==6
    assert all(e['axis']=='shoulder' and e['sign']==1 for e in result['main']['reversals'])
    assert result['main']['scores']['held']['n']==216
    assert result['without56']['scores']['held']['n']==180
    assert result['passed']==d['passed'] and not any(d['passed'].values())
    for k,value in result['held_macro'].items():
        np.testing.assert_allclose(value,d['held_macro'][k],rtol=0,atol=1.e-12)
