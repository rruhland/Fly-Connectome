import numpy as np
from scripts.continual import drive_rally as live,drive_rally_score as review

LIMITS = np.array([[.08]*5,[-1.]*5,[1.]*5])


def test_first_movement_and_estimation_use_only_encoder_history():
    c = live.Observer(LIMITS)
    target = np.zeros(5)
    c.start(target)
    q = target.copy()
    u = np.full(5,.23)
    for i in range(12):
        action,estimate,center = c.action(q,target,u)
        if i==0:
            np.testing.assert_array_equal(action,u)
            assert estimate==1.
        q += .7*action*.08
        target += u*.08
        assert max(abs(action))<=.8 and np.isclose(c.weight.sum(),1.)
    assert abs(estimate-.7)<.06
    assert np.max(abs(target-q))<.004


def test_replacement_serve_retains_belief_with_restored_home():
    c = live.Observer(LIMITS)
    c.start(np.zeros(5))
    c.weight[:] = 0.
    c.weight[0] = 1.
    c.start(np.full(5,.25))
    assert c.weight[0]>.8 and c.last is None
    np.testing.assert_array_equal(c.refs,np.full_like(c.refs,.25))


def test_schedule_changes_independently_of_shot():
    assert [live.setting(1,i) for i in (97,98,196,294)]==[.69,1.31,1.,.69]
    assert live.setting(3,0)==1.31


def test_drop_largest_launch_and_no_new_zeros():
    def scores(y):
        return [dict(returns=n,points=[dict(card={'id':i},actions=[],events=[])]) for i,n in enumerate(y)]
    assert review.compare(scores([1,2,3,4]),scores([1,1,1,1]))['passed']
    assert not review.compare(scores([0,3,3,4]),scores([1,1,1,1]))['passed']
    assert not review.compare(scores([1,1,1,4]),scores([1,1,1,1]))['passed']


def test_recall_conditions_hidden_axes_only_through_association():
    from scripts.continual import joint_recall as body
    grid = body.GRID
    a,c,b = body.profiles(0)
    def likelihood(g):
        return np.exp(-((grid[:,None]-g)/.025)**2)
    rows = [likelihood(g) for g in (a,c,b)]
    known = np.stack(rows)
    masked = likelihood(a)
    masked[:,1:4] = 1.
    recalled = body.posterior(known,masked)
    wrong = body.posterior(np.stack(body.histories(rows)['swapped']),masked)
    np.testing.assert_allclose(recalled.sum(0),1.)
    np.testing.assert_allclose(grid[recalled.argmax(0)],a)
    np.testing.assert_allclose(grid[wrong.argmax(0)],body.settings(0,0)[1])


def test_delayed_encoders_do_not_affect_writes():
    from scripts.continual import joint_recall as body
    tape = np.full((46,5),.1)
    a,b = [body.Actor('independent',tape,LIMITS,np.zeros(5),np.ones(5)) for _ in range(2)]
    for k in range(body.K+body.MASK):
        q = np.zeros(5)
        q[1:4] = k
        np.testing.assert_array_equal(a(k,q,None),b(k,-q,None))
    assert a.log==b.log


def test_visible_gains_match_on_novel_recombination():
    from scripts.continual import joint_recall as body
    for slot in range(4):
        for i in range(12):
            familiar,novel = body.settings(slot,i)
            np.testing.assert_array_equal(familiar[[0,4]],novel[[0,4]])
            assert np.all(familiar[1:4]!=novel[1:4])


def test_partitions_and_recurrence_prior():
    from scripts.continual import factor_recall as memory
    for n,count in enumerate((1,1,2,5,15,52)):
        groups = memory.partitions(n)
        assert len(set(groups))==count
        assert all(sorted(i for g in p for i in g)==list(range(n)) for p in groups)
        assert np.isclose(sum(memory.prior(p) for p in groups),1.)


def test_independent_and_joint_blocks_use_different_evidence():
    from scripts.continual import factor_recall as memory
    x = np.ones((17,5))
    x[:7,0] = 10.
    prior = np.zeros((2,17,5))
    prior[0,1,:] = 1.
    prior[1,-1,:] = 1.
    whole = memory.posterior((prior,memory.FULL),x)
    separate = memory.posterior((prior,memory.SINGLE),x)
    np.testing.assert_allclose(whole,memory.read(prior,x))
    assert whole[1,1]>.8 and separate[1,1]==.5
    np.testing.assert_allclose(separate.sum(0),1.)


def test_inference_is_invariant_to_lesson_order():
    from scripts.continual import factor_recall as memory
    rng = np.random.default_rng(623)
    bank = rng.uniform(size=(4,17,5))
    bank /= bank.sum(axis=1,keepdims=True)
    a,v = memory.infer(bank)
    b,w = memory.infer(bank[::-1])
    assert a==b and np.isclose(v,w)
