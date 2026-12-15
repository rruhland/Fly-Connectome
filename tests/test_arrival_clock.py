import numpy as np
from scripts.continual import arrival_clock as cam, path_condition as path, position_stream as stream
from scripts.continual.arrival_score import advantage


def test_limited_reference_path_respects_realized_not_requested_state():
    r = np.array([[0.,0.],[2.,2.],[0.,0.]])
    np.testing.assert_allclose(path.sample(r,np.array([-1.,.25,1.5,4.])),[[0,0],[.5,.5],[1.,1.],[0.,0.]])
    u = path.command(r,r[0],np.array([[.1,.2],[-1.,-1.],[1.,1.]]))
    np.testing.assert_allclose(u,[[0.,0.],[.8,.8],[-.8,-.8]])


def test_distinct_arrivals_and_stable_ties():
    rows = [dict(index=j) for j in [0,0,1,2,1]]
    assert path.distinct(rows,np.array([1.,2.,3.,3.,2.]),3)==[0,4,3]
    assert path.distinct(rows,np.zeros(5),2)==[0,2]


def test_bias_and_ridge_match_one_pass_fit():
    rng = np.random.default_rng(223)
    x = rng.normal(size=(32,14))
    x[:,0] = 1
    y = rng.normal(size=(32,6))
    f = rng.normal(size=(32,6))
    for n in (1,4,14):
        player = cam.Memory(n)
        for obs,feat,target in zip(f,x,y):
            player.observe(obs,feat,target)
        z = x[:,:n]
        np.testing.assert_allclose(player.coef,np.linalg.solve(z.T@z+np.eye(n),z.T@(y-f)),atol=1.e-12)


def test_label_requires_visible_inbound_reversal_before_cutoff():
    start = np.array([.02,.1,1.3,.1,-4.,-.9])
    f,t = cam.flight(start)
    assert 0<t<f[2] and f[4]>start[4]
    end = [.04,-1.36,.83,.1,-3.6,.7]
    assert cam.measurement([None,end]) is None
    assert cam.measurement([start,None,[.04,-1.45,.83,.1,-3.6,.7]]) is None
    assert cam.measurement([start,[.04,-1.36,.83,.1,3.6,.7]]) is None
    i,y = cam.measurement([start,None,end,None])
    assert i==2
    np.testing.assert_allclose(y[2],2/60+cam.flight(end,True)[0][2])


def test_position_only_stream_and_own_outcome_masks():
    values = [[0.,.2,1.2],None,[0.,.05,1.16],None]
    track = list(stream.difference(values))
    assert track[:2]==[None,None] and track[3] is None
    np.testing.assert_allclose(track[2],[0.,.05,1.16,0.,-4.5,-1.2])
    player = stream.Player(cam.Memory(),True)
    first = player.read(track[2],True)
    player.write(first['frozen']+.02,dict(wins=True,faults=True))
    second = player.read(track[2],True)
    for k in ('reset','faults','frozen'):
        np.testing.assert_array_equal(second[k],first['frozen'])
    assert np.all(second['adapt']>first['adapt'])
    np.testing.assert_array_equal(second['wins'],second['adapt'])
    player.write(None,{})
    assert player.fast['adapt'].n==1


def test_margin_drops_an_entire_launch():
    assert advantage(np.array([1,1,1,0]),np.array([0,0,0,1]),np.array([3,3,4,5]))==0


def test_fused_list_input_is_usable_before_and_after_write():
    x = [0.,.1,1.25,-.2,-4.,-1.]
    prior = cam.Memory()
    p = stream.Player(prior,False)
    predictions = p.read(x,True)
    np.testing.assert_array_equal(predictions['drag'],predictions['delay'])
    p.write(predictions['drag']+.01,{})
    assert p.models['online'].n==1 and prior.n==0


def test_audited_position_and_fused_actions_share_prefix_and_do_not_leak():
    from scripts.continual import position_score as s
    r = s.report()
    assert all(z['n']==z['labels'] for z in r['panels'])
    assert r['branches']==1985
    for i in (0,1):
        with np.load(s.ROOT/f'trial-{i}.npz') as f:
            y = f['outcome'][:,:,0]
            for j in np.flatnonzero(y[:,3]&~y[:,2]):
                assert f['index'][j,2]==1
                assert f['launch'][j] not in f['launch'][:j]
