import numpy as np
from scripts.continual import fast_consensus as fast,fast_consensus_score as study


def test_scalar_match_at_deadlines_and_joint_limits():
    rng = np.random.default_rng(386)
    limits = np.array([[.055]*5,[-1.]*5,[1.]*5])
    stride,lo,hi = limits
    servo = fast.policy.servo.Servo('fixed',limits)
    for _ in range(6):
        ref = rng.uniform(-1.,1.,(5,5))
        goal = rng.uniform(-1.25,1.25,(5,5))
        velocity = rng.uniform(-.08,.08,(5,5))
        clock = np.array([10.,10.00001,19.9999,35.,43.])
        for t in range(46):
            commands = np.array([servo.step(None,r,g,v,c-t)[0] if t<np.ceil(c+2.) else np.zeros(5)
                           for r,g,v,c in zip(ref,goal,velocity,clock,strict=True)])
            actual,median = fast.batch(ref,goal,velocity,clock[:,None],t,limits)
            np.testing.assert_array_equal(median,np.median(commands,axis=0))
            ref = np.clip(ref+stride*commands,lo,hi)
            np.testing.assert_array_equal(actual,ref)


def test_timings_cover_same_stream():
    d = study._read(study.ROOT/'results.json')
    assert all(study.digest(k)==v for k,v in d['pins'].items())
    for segment in ('all','cue','active'):
        for metric in ('n','late'):
            for key,segments in d['metrics'].items():
                assert segments[segment][metric]==sum(r[key][segment][metric] for r in d['roles'].values())
        assert d['metrics']['old'][segment]['n']==d['metrics']['fast'][segment]['n']
    assert d['metrics']['fast']['cue']['n']==221
    assert d['passed']==(d['metrics']['fast']['all']['p99']<d['metrics']['old']['all']['p99'])
