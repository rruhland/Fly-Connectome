import numpy as np
from scripts.continual import single_lesson as motor,single_lesson_score as audit


def test_learned_direction_reproduces_cl369():
    d = motor._read(motor.data.ROOT/'results.json.gz')
    train = [r for r in d['rows'] if r['hit']]
    g = np.array(motor.bank()['matrix'])
    diff = np.array([.23,-.15,.3])
    examples = [dict(train[0],public=e.tolist()) for e in (np.zeros(3),diff)]
    a,b = motor.data.predict(train,examples,'public')
    np.testing.assert_allclose(b-a,diff@g,atol=1.e-10)
    assert np.linalg.norm(motor.update(g,diff*100))<=2.0000001


def test_only_wrist_uses_both_learned_wrist_terms():
    msg = dict(z=list(range(10)),angle=.035)
    v,a = motor.change(msg,'wrist')
    assert not a and v.tolist()==[0,0,0,0,4,0,0,0,0,9]
    np.testing.assert_array_equal(motor.change(msg,'reverse')[0],-np.arange(10))
    assert motor.change(msg,'geometry')[1]==.035


def test_all_placements_and_one_update():
    d = motor._read(motor.ROOT/'results.json')
    assert d['criteria']==audit.criteria(d['stats'])
    assert all(motor.digest(k)==v for k,v in d['pins'].items())
    for group in d['stats'].values():
        assert group['n']==23
        for s in group['scores'].values():
            assert s['stable']<=s['legal']<=s['hit']<=23
            assert s['legal']==group['scores']['frozen']['legal']+len(s['saved'])-len(s['lost'])
            for key in ('n','legal','stable','hit'):
                assert s[key]==s['after_fault'][key]+s['after_win'][key]
