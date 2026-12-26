"""Timing transformations, causal optical learning and active-play audits."""
import gzip
import json

import pytest

from scripts.continual import (
    setup_lesson as fit,
    setup_lesson_cadence as cadence,
    setup_lesson_learn as learn,
    setup_lesson_play as play,
    setup_lesson_play_score as active,
    setup_lesson_score as replay,
)


@pytest.mark.parametrize('skew', [-.002, 0., .002])
def test_ballistic_clock_inverse(skew):
    model = fit.Model(1.1,skew)
    def mark(t):
        y = 2. + 50*t - .5*fit.G*model.scale*t*t
        return t+.05, t+skew*y, y
    a,b,c = map(mark,(0.,.032,.096))
    curve = fit.Arc.issue(a,b,model)
    assert curve.gap(c[1]) == pytest.approx(c[2])
    assert curve.when(a[2]) == pytest.approx(100/(1.1*fit.G)+2*skew)
    acceleration = fit.measure('rise',a,b,c).acceleration
    expected = fit.G*model.scale
    for p,q in ((a,b),(b,c),(a,c)):
        expected *= 1-skew*(q[2]-p[2])/(q[1]-p[1])
    assert acceleration == pytest.approx(expected)


def test_weak_or_implausible_chord_not_learned():
    assert fit.fit([fit.Lesson('fall',-5.,10.,1.)]) == fit.Model()
    assert fit.fit([fit.Lesson('fall',10*fit.G,10.,1.)]) == fit.Model()


def test_missing_forecast_target_means_no_lesson():
    points = [(0.,-.03,8.),(0.,-.01,7.),(.04,.03,4.),(.08,.06,None)]
    out, lessons = fit.record(points,[])
    assert not lessons and 'error' not in out['fall']


def test_reject_future_lesson_and_out_of_order_receipts():
    a,b = (0.,-.01,4.),(.05,.04,5.)
    with pytest.raises(ValueError):
        fit.decision(a,b,[],[fit.Lesson('fall',fit.G,10.,.06)],'rise')
    with pytest.raises(ValueError):
        fit.record([b,a],[])


def test_changing_future_marks_cannot_change_issued_arc():
    path = [(i*.032, i*.032-.01, y) for i,y in enumerate([8.,5.,2.,3.,4.,5.,4.,2.,3.])]
    def forecast(p):
        return fit.record(p,[])[0]['rise']['predicted']
    assert forecast(path) == forecast(path[:5]) == forecast(path[:6]+[(.2,.19,10.)])


@pytest.mark.parametrize('periods, expected', [
    ([0.,.032,.080,.112], 1.5), ([0.,.032,.064,.096], 1.)])
def test_displacement_flanks_cancel_quadratic_acceleration(periods, expected):
    points = []
    for t in periods:
        y = 45*t - 50*t*t
        points.append(dict(stamp=t, gap=y, x=y, fixed=y))
    w, = cadence.blocks(points)
    assert w['long']==(expected>1)
    assert w['gap']['actual']==pytest.approx(expected*w['gap']['predicted'])


def test_encoder_uses_only_delivered_brackets():
    path = [(0.,0.),(.033,3.),(.066,4.)]
    assert cadence.arm_travel(path,.055,.06)==pytest.approx(3*.015/.033)
    with pytest.raises(ValueError):
        cadence.arm_travel(path,.078,.05)


def test_equal_exposure_spacing_for_all_phases():
    for p in range(25):
        clock = play.Cadence(p)
        t = 0.
        intervals = []
        for i in range(100):
            before = t + clock.residual(i)
            step = .048 if clock.random()<.088 else .032
            if step==.048:
                intervals.append(i)
            t += step
            assert t+clock.residual(i+1)-before==pytest.approx(.03328)
        assert len(intervals)==8
        assert {b-a for a,b in zip(intervals,intervals[1:])}=={12,13}


def test_history_starts_stamped_and_uses_only_earlier_votes():
    example = [dict(long=True,gap=dict(moving=True,actual=1.,predicted=1.))]
    votes = list(learn.choose([example,[]]))
    assert not votes[0]['equal'] and votes[1]['equal']
    assert not list(learn.choose([[]]))[0]['equal']


def test_skip_free_contact_and_require_unbroken_power():
    ok, no = dict(speed=.0501,rise=.045), dict(speed=.05,rise=.045)
    assert active.powered([no,ok,no,ok]) == 1


def test_archived_costed_counts_and_public_trace_integrity():
    pilot = json.loads(gzip.decompress(replay.OUT.read_bytes()))
    assert pilot['stats']['desk']['rise']['n']==8
    rows = [row for g in range(4) for row in active.read_active(g)]
    assert len(rows)==12
    summary = active.summarize(rows)
    assert summary==json.loads((play.ROOT/'active.json').read_text())['summary']
