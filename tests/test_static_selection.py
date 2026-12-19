from scripts.continual import wrist_pitch as fit,static_selection as job,static_selection_score as score


def test_never_admit_a_blank_with_a_candidate():
    rows = [dict(empty=[False,False],held=[8.,5.],delta=d) for d in (0,0,24,24)]
    rows[0]['held'] = [None,8.]
    assert job.allowed(rows)
    rows[-1]['empty'][0] = True
    assert not job.allowed(rows)
    assert not job.allowed(rows[:2])


def test_reliable_coverage_over_centering():
    def rank(held):
        return fit.rank([dict(held=held,blank=False)],6)
    assert rank([1.,1.])>rank([None,96.])
    assert rank([15.,16.])>rank([13.,90.])


def test_stereo_and_flight_requirements_both_bind():
    def row(i,y):
        return dict(case=i,original=dict(flights=4),pitched=dict(flights=y,early=dict(early_stereo=True)))
    assert not score.outcome([])['passed']
    assert not score.outcome([row(0,7),row(1,3)])['passed']
    a,b = row(0,6),row(1,5)
    assert score.outcome([a,b])['passed']
    b['pitched']['early']['early_stereo'] = False
    assert not score.outcome([a,b])['passed']
