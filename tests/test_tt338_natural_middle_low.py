from scripts.experimental import tt338_natural_middle_low as t


def test_generator_never_replaces_the_opening_or_ordinary_fallback():
    c=t.base.checked()['assessment'][0]
    assert t.proposals(c,0)==t.base.ORIGINAL(c,0)
    a,b=t.proposals(c,1),t.proposals(c,2)
    assert [q['rank'] for q in a]==list(range(len(a)))
    assert sorted(q['sector'] for q in a[:3])==['core','forward_low','forward_low']
    assert a[3:]==t.base.ORIGINAL(c,1)[3:]
    assert a==t.proposals(c,1) and a[:3]!=b[:3]


def test_all_real_natural_forecast_classifications_match_the_independent_native_observations():
    t.checked();d=t._read(t.SCREEN)
    assert d['advance'] and len(d['successes'])>=2
    assert all(r['qualified_isolated']==r['seen_actual_strict'] for r in d['rows'])
    assert all(r['matches_original_moving_native_tape'] for r in d['rows'])
    assert max(r['max_low_depth_extrema_difference_m'] for r in d['rows'] if r['qualified_isolated'])<1e-9
