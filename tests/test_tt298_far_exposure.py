from scripts.experimental.tt298_far_exposure import labels, stage, repeated


def test_regions_are_physical_axes_not_stratum_names():
    assert labels((-4,25,2)) == ['all','high','outer']
    assert labels((0,19,3)) == ['all','low']
    assert labels((-3,22,0)) == ['all','other']


def test_native_legal_bounce_and_accepted_cell_are_different_stages():
    assert stage([],0,2) == 'untested_after_earlier_commit'
    t=dict(windows=100,verified=18,isolated_legal_bounces=17,same_sector_geometry=0,accepted=False)
    assert stage([t],None,0) == 'legal_bounce_but_no_cell_certificate'
    assert stage([dict(t,same_sector_geometry=1,accepted=True)],0,0) == 'accepted_in_a_plan'


def test_exact_same_draw_does_not_mean_same_actual_later_offer():
    base=dict(course='x',release=1,leg=2,kind='later',far_delivery=True,portfolio='identical')
    data=[dict(base,actual_far_input='feed_one',actual_identity='one'),dict(base,actual_far_input='feed_two',actual_identity='two')]
    t=repeated(data)['later']
    assert t['repeated_exact_assignment']==1
    assert t['repeated_exact_far_input']==t['exact_incoming_when_multiple_deliveries']==0
    assert t['distinct_legal_native_ids']==2
