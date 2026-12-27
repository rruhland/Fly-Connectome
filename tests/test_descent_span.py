import pytest
from scripts.continual import descent_span as s, descent_span_score as audit


def test_age_is_checked_at_the_previous_poll_and_endpoint_must_arrive():
    a = (0.,.01,.2,-1.)
    b = (.096,.02,.08)
    v = s.secant(a,b,.096,.144,True)
    assert v['vz']==pytest.approx(-1.25) and v['z']==b[2]
    assert s.secant(a,b,.096,.155,True) is None
    assert s.secant(a,b,.096,.09,True) is None
    assert s.secant(a,b,.095,.11,True) is None
    assert s.secant(a,b,.096,.11,False) is None


def test_two_visible_endpoints_with_limited_duration_and_displacement():
    a = (0.,.01,.2,-1.)
    for b in (None,(.096,.045,.08),(.096,.02,.20),(.096,.02,-.20),(.08,.02,.1),(.116,.02,.1)):
        assert s.secant(a,b,b[0] if b else .096,.12,True) is None
    assert s.secant((*a[:3],1.),(.096,.02,.08),.096,.12,True) is None


def test_substitutes_and_wrong_sign_must_be_reported_alongside_recovery():
    data = audit.pair.read(s.ROOT/'results.json.gz')
    changed = [r for r in data['rows'] if 'proof' in r]
    seen = []
    for r in changed:
        i = r['i']
        tape = s.double.ROOT/r['panel']/str(i//24)/f"active-{s.one.key(r['panel'],i)}.json.gz"
        q, = audit.pair.read(tape)
        _,_,e = audit.observation(q)
        assert e==r['event']
        if e is None:
            assert r['comparison']['changes']==0
        else:
            seen.append(e)
    assert len(seen)==16
    assert sum(e['contrast']>0 for e in seen)==3
    assert sum(e['lateral']+e['vertical'] for e in seen)==64
    assert audit.previous.total(changed,'span')==data['stats']['affected']['span']
    assert sum(bool(r['span']['n']) and not r['double']['n'] for r in changed)==10
    assert all(not r['double']['n'] or r['span']['n'] for r in changed)


def test_posthoc_exposure_alignment_and_timing_contrasts():
    from collections import Counter
    from scripts.continual import descent_span_timing as t
    saved = t.read(s.ROOT/'exposures.json.gz')
    assert saved==t.data()
    cases = [x for x in saved['rows'] if x['event']]
    assert Counter(x['kind'] for x in cases)==dict(after=7,across=9)
    assert Counter(x['case'] for x in cases)==dict(expiry=9,brake=5,later=2)
    assert saved['branches']['consistent']==dict(powers=11,openings=7)
    assert saved['desk']==dict(total=12,point=12,retained=0)
