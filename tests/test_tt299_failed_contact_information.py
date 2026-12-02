from scripts.experimental import tt299_failed_contact_information as audit


def test_scheduled_ticks_only_use_free_flight_not_preceding_or_landing_frame():
    events=[dict(kind='separation',time=.10),dict(kind='bounce',time=.20)]
    r=audit.elapsed(events,events[0])
    assert r['scheduled_30hz_between']==[4,5]
    assert audit.elapsed(events,None) is None


def test_incoming_fingerprint_changes_when_only_separation_changes():
    f=dict(kind='contact',time=.1)
    s=dict(kind='separation',time=.11,collider='rival_racket',velocity=[0.,-2.,0.])
    b=dict(kind='legal_return',time=.2)
    o=dict(far_contact=f,near_bounce=b)
    s2={**s,'velocity':[0.,-2.4,0.]}
    assert audit.incoming([f,s,b],o)!=audit.incoming([f,s2,b],o)


def test_complete_archive_requires_same_measured_card():
    a=dict(ready=[0.],cards=[dict(id=1)],rows=[])
    b=dict(ready=[0.],cards=[dict(id=2)],rows=[])
    try:
        audit.matched_roles(a,b)
    except ValueError as e:
        assert 'Nonidentical' in str(e)
    else:
        raise AssertionError('Launch mismatch passed')
