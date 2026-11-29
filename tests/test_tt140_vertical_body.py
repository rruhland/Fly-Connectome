
from scripts.experimental import tt140_vertical_body as t
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_first_locates_a_conservative_bounded_transition():
    e=t.find_first(0.,1.,lambda q:q>=.275)
    assert .275<=e<.2751
    assert t.find_first(0.,1.,lambda q:False) is None


def test_stock_cad_proves_a_disconnected_aligned_drop():
    d=_read(t.OUT)
    assert .00399<d['first_aligned_penetration_m']<.00401
    assert .12599<d['first_aligned_clear_below_table_m']<.12601
    previous=d['previous_shelves']
    assert len(previous)==3 and all(x['supported'] and x['alternate'] is None for x in previous)
    for q in (v for v in d['rows'] if v['drop'] in {.026,.048,.066}):
        assert q['at_original_xy_table']['m']<-.021
        assert .09162<q['min_retreat_m']<.09166
        assert q['retreated_table']['m']>=.00099999


def test_actual_three_strata_replay_is_bound_to_the_frozen_course():
    d=_read(t.STOCK_OUT)
    plan=_read(t.STOCK_PLAN)
    assert d['complete'] and d['protocol']==_hash(t.STOCK_PLAN)
    assert plan['source_sha256']==d['source']
    assert plan['observations']['central-low']=={'contacts':10,'offers':56,'legal':0}
    assert plan['observations']['central-higher']=={'contacts':384,'offers':397,'legal':355}
    low=[r for r in d['rows'] if r['role']=='central-low']
    assert len(low)==10 and all(not r['interior'] and not r['legal'] for r in low)
    assert all(r['clearance']['penetration_samples']==0 for r in d['rows'])
    assert next(r for r in d['rows'] if r['role']=='central-routine')['interior']
