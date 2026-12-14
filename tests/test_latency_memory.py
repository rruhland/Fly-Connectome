import numpy as np
from scripts.continual import latency_memory as study
from scripts.continual import latency_capture as c


def test_rate_limit_catch_up_and_empty_queue():
    u = np.zeros((2,32,5))
    u[0,0] = -.8
    u[1,0] = .8
    limits = np.tile(np.array([.1,-1.,1.])[:,None],(1,6))
    plans = c.schedules(u,np.zeros(6),limits)
    np.testing.assert_array_equal(plans[[0,3]],u)
    np.testing.assert_array_equal(plans[:,0],u[[0,0,1,1],0])
    np.testing.assert_allclose(plans[1,:3,0],[-.8,.8,.8])
    delayed = c.lagged(plans)
    assert not delayed[:,0].any()
    np.testing.assert_array_equal(delayed[:,1:],plans[:,:-1])


def test_unchosen_future_readings_and_awards_never_change_first_choice():
    with np.load(c.DATA) as data:
        packet = dict(data)
    md = study.read(c.ROOT/'cases.json')['rows'][133:220]
    weights = study.train(**{k:v[:133] for k,v in packet.items() if k!='paid'})
    part = {k:v[133:220].copy() for k,v in packet.items()}
    old = study.score_stream(md,part,weights,'carry')
    assert old[0,0]==0
    np.testing.assert_array_equal(old[1:,0],old[:-1,1])
    # The second motion's reward was never available before the second choice.
    part['paid'][:]=~part['paid']
    new = study.score_stream(md,part,weights,'carry')
    np.testing.assert_array_equal(old[:,:3],new[:,:3])
    part['encoder'][0,1:] = 1.e6
    np.testing.assert_array_equal(new,study.score_stream(md,part,weights,'carry'))


def test_held_panels_reproduce_original_motor():
    r = study.report()
    assert r==study.read(c.ROOT/'results.json')
    assert [p['n'] for p in r['panels']]==[87,55]
    assert r['totals']['nominal']==84


def test_first_control_indistinguishable_for_this_pair_of_strokes():
    with np.load(c.DATA) as data:
        np.testing.assert_array_equal(data['command'][:,0],data['command'][:,1])
        np.testing.assert_array_equal(data['paid'][:,:,0],data['paid'][:,:,1])
    result = study.report()
    assert result['informed'] and not result['carry']
    for p in result['panels']:
        for key in ('reset','opposite','wins','faults'):
            np.testing.assert_array_equal(np.array(p['records'][key])[:,3],
                                          np.array(p['records']['carry'])[:,3])
