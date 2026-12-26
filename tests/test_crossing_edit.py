import numpy as np

from scripts.continual import crossing_edit as edit, crossing_edit_score as score


def test_pulse_ends_before_arrival():
    w = edit.pulse(16)
    assert np.all((w[:9]>0.) & (w[:9]<=1.))
    np.testing.assert_allclose(w[:9],w[:9][::-1])
    np.testing.assert_array_equal(w[9:],0.)


def test_unreadable_crossing_keeps_the_plan():
    class Fixed:
        def predict(self,prefix,commands):
            return np.zeros((len(commands),1+commands.shape[1],5))
    def pose(q):
        return np.tile([0.,2.,0.,0.,1.,0.],(len(q),1))
    limits = np.array([[.1]*5,[-1.]*5,[1.]*5])
    settings = Fixed(),pose,np.zeros(3),limits
    cmd = np.full((16,5),.2)
    delta,cut,info = edit.plan(settings,[0.,1.,.4,0.,-4.,0.],
                               np.zeros((2,5)),np.zeros(5),cmd)
    assert cut is info is None
    np.testing.assert_array_equal(delta,0.)


def test_paired_native_decisions_and_signed_motion():
    evidence = score.archive.read(edit.ROOT/'trials.json.gz')
    report = score.summarize(evidence['rows'])
    assert report['reissues']==216 and report['edited']==3
    assert report['awards']['toward']['losses']==[0,0,0]
    assert report['awards']['toward']['sustained_save']==1
    assert report['awards']['opposite']['sustained_save']==0
    for r in evidence['rows']:
        k = edit.model.start(r['key'])
        for t in r['trials']:
            u = np.asarray(t['rates'])[:,:min(t['steps'])]
            assert np.max(abs(u))<=.8
            assert np.all(u[:,:k]==u[:1,:k]) and np.all(u[:,k+9:]==u[:1,k+9:])
            if t['predicted'] is None:
                assert np.all(u==u[:1])
            else:
                assert abs(u-u[:1]).max()<=edit.MAX_EDIT+1.e-12
                x,y,z = t['delivered']['crossing']
                assert y['mm']<x['mm']<z['mm']
