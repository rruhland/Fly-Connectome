from scripts.experimental import tt542_retention_report as R


def test_first_playable_opening_skips_identical_no_feed(monkeypatch):
    monkeypatch.setattr(R.T.S.V.T.origin,'arrival',lambda e,p:'same actual flight')
    no_feed=dict(card=dict(id=1),shot=dict(id=1),events=[],placements=dict(delivered=[]),
                 counted_times=[],actions=[[0.]],offers=0)
    events=[dict(kind='legal_return',side=1,time=.1),dict(kind='legal_return',side=-1,time=.2),
            dict(kind='legal_return',side=1,time=.4),dict(kind='point',winner=1,time=.6)]
    d=dict(far_contact=dict(step=1),near_contact=dict(touch=True))
    p=dict(card=dict(id=2),shot=dict(id=2),events=events,placements=dict(delivered=[d]),
           counted_times=[.4],actions=[[0.]]*80,offers=1)
    game=dict(points=[no_feed,p])
    rows,flag=R.compare(game,game)
    assert not rows[0]['first_both_offered']
    assert flag['point_index']==1 and flag['same_flight_and_signed_prestrike'] and flag['pay']==[True,True]
