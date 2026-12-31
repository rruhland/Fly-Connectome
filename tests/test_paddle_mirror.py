import numpy as np
import pytest
from scripts.continual import paddle_mirror as mirror, paddle_mirror_score as study
from scripts.continual.paddle_mirror import court


@pytest.fixture(scope="module")
def params():
    p,ids=study.conditions()
    assert len(p)==len(np.unique(ids,axis=0))==180
    return p[[0,23,127]]


def test_stationary_all_curves(params):
    x=mirror.Replay(params).play(np.zeros((len(params),24,3)))
    baseline=court.Court(params).advance(np.zeros((len(params),24,5)),dense=True)
    np.testing.assert_array_equal(x,baseline)
    assert len(court.contacts(x[0]))>=2


def test_all_interior_samples_are_linear_and_do_not_reapply_actuation(params):
    q=np.array([[3,1,-1],[-2,11,4],[-8,10,6],[1,0,0]],float)
    p=params[[0,0]].copy()
    p[1,31:58]=2.
    p[1,144:]=.6
    x=mirror.Replay(p).play(np.stack([q,q]))
    np.testing.assert_array_equal(x[0],x[1])
    prev=np.vstack([np.zeros(3),q[:-1]])
    k=np.arange(1,23)
    times=np.where(k==5,.21,np.where(k==21,.96,(k-(k>5)-(k>21))/20.))
    expected=prev[:,None]+times[:,None]*(q-prev)[:,None]
    np.testing.assert_allclose(x[0,:,:,2:5],expected,atol=2.e-12,rtol=0.)
    np.testing.assert_allclose(x[:,:,:,[1,5]],0.,atol=2.e-12)


def test_completed_intervals_only(params):
    y=mirror.Stream(params,7.)
    q=np.array([[0,0,0],[1,1,1],[3,3,1],[-4,0,10],[1,3,2]],float)
    t=np.array([0.,.015,.042,.122,.139])
    outputs=[]
    for i,n in enumerate([0,1,2,1],1):
        outputs.append(y.accept(7.+t[i],q[i]))
        assert outputs[-1].shape==(3,n,22,26)
    dense=np.concatenate(outputs,axis=1)
    expected=mirror.Replay(params).play(np.repeat(mirror.resample(t,q)[None],3,0))
    np.testing.assert_allclose(dense,expected,atol=2.e-10,rtol=0.)
    with pytest.raises(ValueError):
        y.accept(7.12,q[-1])
    with pytest.raises(ValueError):
        y.accept(7.24,q[-1])


def test_contact_reduction(params):
    t,_,q,_=next(study.study.source.target())
    y=mirror.resample(t,q)
    z=study.trajectory(params,y)
    dense=mirror.Replay(params).play(np.repeat(y[None],3,0))
    for expected,measured in zip(dense,z,strict=True):
        table=court.contacts(expected)
        assert measured[0]==len(table)>=1
        np.testing.assert_allclose(measured[[1,2,4,5,6]],table[0,[3,0,1,2,4]],atol=1.e-10)


def test_reject_bad_sequences(params):
    bad=params.copy()
    bad[0,112]=.1
    with pytest.raises(ValueError):
        mirror.Replay(bad)
    a=mirror.Replay(params)
    for v in (np.ones((3,1,5)),np.ones((2,1,3)),np.full((3,2,3),np.nan),np.full((3,2,3),513.)):
        with pytest.raises(ValueError):
            a.play(v)
    with pytest.raises(ValueError):
        mirror.resample([0.,.2],np.zeros((2,3)))


def test_archive_metrics_and_time_reference():
    with np.load(study.ARCHIVE,allow_pickle=False) as archive:
        data=archive["data"]
        ix=list(archive["labels"])
        assert data.shape==(18,15,180,7)
        pairs={label:study.metrics(data[:,ix.index(label)],data[:,0]) for label in
              ("roll_table_fixed","roll_table_carry","step_table_carry","lag")}
        assert pairs["roll_table_carry"]["later_reference"]==2515
        assert pairs["step_table_carry"]["second_wrong"]==123
        assert pairs["roll_table_carry"]["rise_mm"]["mean"]<pairs["lag"]["rise_mm"]["mean"]
        assert pairs["lag"]["rise_mm"]["mean"]<pairs["roll_table_fixed"]["rise_mm"]["mean"]
