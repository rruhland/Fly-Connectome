import numpy as np
import pytest

from scripts.continual import return_speed as m


def trajectory(reverse=False):
    return [m.Point(float(t),0.,.20-.4*t+(-1 if not reverse else 1)*4.905*t*t)
            for t in (0,.032,.064,.096)]


def test_gravity_correction_and_learning_from_measured_descents():
    p,a,b,c = trajectory()
    bank = m.Estimator()
    v,prev = m.secant(a,c),m.secant(p,a)
    target = m.secant(b,c)
    assert bank.correct(v,prev,.064,'carry')==v
    assert bank.correct(v,prev,.064,'gravity')==pytest.approx(target)
    for _ in range(20):
        bank.fit(p,a,b,c)
    assert target<bank.correct(v,prev,.064,'carry')<v
    assert bank.n==20
    bank.fit(*trajectory(True))
    bank.fit(p,a,b,b)
    assert bank.n==20


def recover(skip=1,paired=True,active=True,dx=0.,stamp=.096):
    m0 = m.Descent(m.Estimator(),'secant')
    for q in trajectory()[:2]:
        m0.read(q.stamp,(0.,q.z),False,True,True,q.stamp+.01,True)
    for j in range(skip):
        m0.read(.064+.012*j,(1.,-500.),True,True,True,.082,False)
    return m0.read(stamp,(dx,trajectory()[-1].z),False,paired,active,stamp+.005,False)


def test_rejected_position_never_supplies_the_estimate():
    assert recover()['vz']==pytest.approx(m.secant(trajectory()[1],trajectory()[-1]))
    for kw in [dict(paired=False),dict(active=False),dict(dx=.034),dict(skip=2),dict(skip=0),dict(stamp=.120)]:
        assert recover(**kw) is None


def test_fresh_timestamp_required():
    d = m.Descent(m.Estimator(),'reset')
    with pytest.raises(ValueError):
        d.read(.01,(0.,0.),False,True,True,0.,False)


def test_branch_uses_full_chronology_of_own_measurements():
    from scripts.continual import return_speed_score as s
    data = s.pair.read(s.ROOT/'check-0.json.gz')
    bank = m.Estimator()
    for i,r in enumerate(data['rows']):
        assert r['prior']['carry']==bank.n
        assert r['prior']['reset']==0
        pt = s.task.path('carry',i)
        z, = s.pair.read(pt if pt.exists() else s.task.origin(i))
        assert s.audit(z,bank,'carry')==r['recovery'].get('carry',[])
    assert np.linalg.eigvalsh(bank.xx).min()>=1.


def test_speed_correction_reaches_the_packet_but_does_not_change_the_action():
    import json
    from scripts.continual import return_speed_influence as s
    comparisons = json.loads((s.ROOT/'influence.json').read_bytes())
    for k,t in comparisons.items():
        assert s.contrast(k)==t
        assert t['different'] and not any(t['steps'].values())


def test_history_comparisons_hold_current_evidence_fixed():
    import json
    from scripts.continual import return_speed_swap as m
    archived = json.loads((m.task.ROOT/'swap.json').read_bytes())
    assert archived==m.summary()
    assert archived['prior']['groups']==4
    assert not any(r['slot']==3 for r in archived['rows'])
    assert archived['down']['mae']['equal']<archived['down']['mae']['own']
