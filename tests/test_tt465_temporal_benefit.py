import numpy as np

from scripts.experimental.tt465_temporal_benefit import OPTIONS, Selector, irls, p_of, treatment


def model(p, width):
    return dict(mean=np.zeros(width), scale=np.ones(width),
                coefs=np.r_[np.log(p/(1-p)), np.zeros(width)])


def test_baseline_answerability_and_signed_treatment_are_separate():
    f=np.zeros(48)
    a=np.zeros((18,5)); a[OPTIONS[0],0]=.4
    w=len(treatment(f,a[OPTIONS[0]]))
    support={str(j):dict(rescue=dict(zip(("1","2"),(int(j==OPTIONS[0]),0))),
                         challenged={"1":1,"2":0}) for j in OPTIONS}
    info=dict(library=a.tolist(),seen_paid=[np.ones(21)],support=support,
              effect={"0":model(.64,w),"1":model(.31,w)})
    risk=Selector(dict(info,base=model(.80,48)),"learned")
    useful=Selector(dict(info,base=model(.18,48)),"learned")
    assert risk(1,f,np.zeros(21))[0] is None
    assert useful(1,f,np.zeros(21))[0]==OPTIONS[0]
    assert useful(1,f,np.ones(21))[0] is None
    assert useful(2,f,np.zeros(21))[0] is None


def test_treatment_readout_uses_measured_motion_directions():
    f=np.zeros(48);f[21]=.7;f[26]=.3;f[31]=.2;f[36]=.6
    a=np.array([.25,0,0,0,0])
    positive=treatment(f,a)
    negative=treatment(f,-a)
    assert np.any(positive!=negative)
    assert np.isclose(positive[18],a[0]*f[21])
    assert np.isclose(positive[18],-negative[18])


def test_regularized_causal_readout():
    m=irls([[-3],[-2],[-1],[1],[2],[3]],[0,0,0,1,1,1],list(range(6)),penalty=2.)
    left,right=p_of(m,[[-2],[2]])
    assert left<.5<right
