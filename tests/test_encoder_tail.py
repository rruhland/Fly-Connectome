import json
import numpy as np

from scripts.continual import encoder_tail as study, follow_lift, centered_setup


def test_command_response_needs_no_correction():
    predictor = study.Tail()
    bank = np.zeros((3,8))
    bank[0,0],bank[1,1],bank[2,3] = 1.,1.,1.
    commands = np.random.default_rng(1120).normal(size=(40,3))
    for i,u in enumerate(commands):
        q = [commands[i-lag,j] if i>=lag else 0. for j,lag in enumerate((1,2,4))]
        np.testing.assert_allclose(predictor.observe(q,bank),0,atol=1.e-12)
        predictor.accept(u)


def test_horizon_uses_only_completed_measurements():
    m = study.Tail()
    weights = np.zeros((3,8))
    x = m.observe([1.,1.,1.],weights)
    assert not np.any(x)
    m.accept([0.]*3)
    y = m.observe([2.,2.,2.],weights)
    assert (y[0]>0).all() and not y[1:].any()
    m.reset()
    assert not m.queue and not m.q and not m.u.any() and m.rhs.any()
    m.clear()
    assert not m.rhs.any()


def test_real_motion_is_a_separate_criterion():
    d = json.loads((study.ROOT/'results.json').read_text())
    real,sim = (d['stats'][k] for k in ('real','sim'))
    assert real['all']['n']==8*14*4 and sim['all']['n']==26*14*4
    assert sim['later']['carry']<sim['later']['base']
    assert real['reverse']['carry']>real['reverse']['base']
    assert not d['passed']


def test_tool_effect_must_beat_rigid():
    d = json.loads((follow_lift.ROOT/'results.json').read_text())
    assert not d['checks']['specific'] and not d['passed']
    assert d['readouts']>1000
    for role in follow_lift.ROLES:
        assert len(d['groups'][role])==32
        assert len(d['waits'][role])==4
        assert not any(r['allowed'] or r['wrote'] for r in d['waits'][role])


def test_reduce_opposed_pitch_without_changing_sum_or_time():
    for total in range(-33,34):
        axes = [[0]*5,[1,-3,total,3,4]]
        a,b = centered_setup.center(axes)
        assert sum(b[1:4])==total and np.ptp(b[1:4])<=1
        assert b[0]==1 and b[4]==4
    original,stops = centered_setup.source.base.calibration()
    new,other = centered_setup.calibration()
    assert stops==other and np.array_equal(original[:stops[1]],new[:stops[1]])
    assert np.array_equal(original[:,[0,4]],new[:,[0,4]])
    assert original[-1,1:4].sum()==new[-1,1:4].sum()
    assert abs(np.diff(new,axis=0)).max()<=2*360/4096


def test_sustained_window_audit_and_held_ball():
    d = json.loads((centered_setup.ROOT/'results.json').read_text())
    assert d['passed']==all(d['checks'].values())
    for role,s in d['statistics'].items():
        assert len(d['groups'][role])==32 and len(d['waits'][role])==4
        assert not any(r['allowed'] or r['wrote'] for r in d['waits'][role])
        seen = []
        for r in d['groups'][role]+d['waits'][role]:
            blade = r['recovery']['blade']
            checks = blade['windows']
            assert len(checks)==13 and checks[0]['flag']==blade['flag']
            if any(w['path']>1 or w['speed']>50 for w in checks):
                seen.append(r['seed'])
        assert seen==s['sustained']
    assert d['statistics']['old_carry']['all']['second']==23


def test_grouped_rates_preserve_both_calibration_poses():
    from scripts.continual import even_setup
    import pytest
    old,stops = centered_setup.calibration()
    new,other = even_setup.calibration()
    assert stops==other and len(old)==len(new)
    assert np.array_equal(old[:stops[0]],new[:stops[0]])
    for start,end in zip(stops,stops[1:]):
        assert np.array_equal(old[end-16:end],new[end-16:end])
        delta = np.diff(new[start-1:end],axis=0)
        assert np.max(abs(delta))<=2*even_setup.STEP
        assert np.array_equal(abs(delta).sum(axis=0),abs(delta.sum(axis=0)))
    with pytest.raises(ValueError):
        even_setup.segment(np.zeros(5,int),np.full(5,7),3)


def test_setup_comparison_prevents_counting_reassigned_wins():
    from scripts.continual import even_setup
    previous = json.loads((centered_setup.ROOT/'results.json').read_text())
    d = json.loads((even_setup.ROOT/'results.json').read_text())
    assert d['passed']==all(d['checks'].values())
    assert all(d['statistics'][k]==s for k,s in previous['statistics'].items())
    for k in ('even_carry','even_static'):
        first = [r for r in d['groups'][k] if not r['offer']]
        assert len(first)==4 and len(d['groups'][k])==32
        assert len(d['waits'][k])==4
        assert not any(r['wrote'] or r['allowed'] for r in d['waits'][k])
        assert all(len(r['recovery']['blade']['windows'])==13 for r in first)
    for key,compare in d['contrasts'].items():
        tag,role,ref,other = key.split('_')
        a,b = (d['statistics'][k]['all'] for k in (tag+'_'+role,ref+'_'+other))
        for metric in ('second','pair'):
            change = compare['changes'][metric]
            assert a[metric]-b[metric]==change['net']==len(change['gains'])-len(change['losses'])
