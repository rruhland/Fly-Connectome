import numpy as np
from scripts.experimental import tt833_translated_stroke as T, tt836_clearance_memory as Q
from scripts.experimental.tt4_transfer_trial import _read,_hash

H,N = Q.H,Q.N


def test_translation_geometry_and_failed_outcomes():
    s = _read(T.ROOT/'summary.json')
    assert s['protocol']==_hash(T.PLAN) and s['bank']==_hash(T.BANK)
    with np.load(T.BANK) as z:
        assert z['delta'].shape==(960,14,5)
        assert -.05<np.median(z['estimate'])<-.04
    assert not s['advance'] and s['pooled']['legal']==[44,34,41,36]


def test_outgoing_feedback_timing():
    v = [0.,-.08,1.,0.,4.,1.]
    assert H.sight([(2,v)])==1.+.02*(1.-4.905*.02)
    assert H.sight([(3,[0,.05,1,0,4,1])]) is None
    choice = dict(net=dict(use=False))
    Q.feedback(None,None,choice,dict(outgoing=[[4,v]]),3)
    assert choice['net']['sight'] is None
    Q.feedback(None,None,choice,dict(outgoing=[[4,v]]),4)
    assert choice['net']['sight']==H.sight([(4,v)])
    s = _read(H.ROOT/'summary.json')
    assert s['choice']=='carry' and s['rows']==_hash(H.ROOT/'rows.json.gz')
    assert s['all']['reply']==21 and s['all']['next_fault']==16
    assert s['early']['scores']['carry']['risk']==10


def test_carried_states():
    s = _read(Q.ROOT/'summary.json')
    assert s['protocol']==_hash(Q.PLAN)
    assert s['starts'][0]['height'] is None
    for a,b in zip(s['ends'][:-1],s['starts'][1:],strict=True):
        assert a['height']==b['height']
    m = Q.Memory('carry',s['ends'][-1])
    assert m.state()==s['ends'][-1] and m.seen==[39,3135]
    e = dict(net=dict(features=np.ones(len(m.height.w)),expected=1.,sight=.8))
    m.update(e,False)
    m.update(e,True)
    assert m.seen==[40,3136] and m.state()!=s['ends'][-1]


def test_native_net_credits():
    s = _read(N.ROOT/'summary.json')
    assert not s['advance'] and not s['learned']
    assert s['pooled']==N.stats(s['rows'])
    assert s['pooled']['legal']==[66,68,49] and s['physical']['legal']==[23,26,14]
    for name,h in s['files'].items():
        f = N.ROOT/name
        assert _hash(f)==h
        z = _read(f)
        assert z['protocol']==s['protocol']
        assert all(v['replayed'] for r in z['rows'] for v in r['results'])
