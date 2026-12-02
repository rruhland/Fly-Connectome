import numpy as np

from scripts.experimental import tt325_local_motor_transfer as t


def path(times, depths):
    a=np.zeros((len(times),10))
    a[:,0]=times
    a[:,2]=depths
    return a


def test_common_plane_uses_only_one_finely_sampled_crossing():
    a=path([.2,.202,.204],[-1.09,-1.11,-1.13])
    a[1:,1]=[.30,.40]
    assert np.allclose(t.crossing(a)[[0,1,2]],[.201,.15,-1.10])
    assert t.crossing(path([.20,.30],[-1.09,-1.11])) is None
    assert t.crossing(path([.20,.202,.204,.206],[-1.09,-1.11,-1.08,-1.12])) is None
    assert t.crossing(path([.2,.202],[-1.15,-1.17])) is None


def test_new_clock_or_spin_alone_is_not_a_supported_neighborhood_change():
    anchor=np.zeros(10)
    candidate=np.zeros(10)
    candidate[0]=.08
    candidate[7:]=[15,10,3]
    s=t.comparison(candidate,anchor)
    assert s['distance']==0 and not s['nontrivial']
    candidate[1]=.033
    assert t.comparison(candidate,anchor)['nontrivial']


def test_sealed_selection_is_disjoint_capped_and_independent():
    p=t._read(t.PLAN);s=t._read(t.SELECTION);a=t._read(t.ASSESSMENT)
    assert s['protocol_sha256']==t._hash(t.PLAN)
    assert s['stationary_sha256']==t._hash(t.STATIONARY)
    assert a['physical_selection']==t.digest_json(s)
    assert len(s['rows'])==len(p['cards'])==t.INVITATIONS
    assert sum(s['eligibility_counts'].values())==t.INVITATIONS
    assert len({c['id'] for c in p['cards']})==t.INVITATIONS
    assert len({c[k] for c in p['cards'] for k in ('seed','reply_seed')})==2*t.INVITATIONS
    assert not set(t.ANCHORS)&{c['id'] for c in p['cards']}
    assert [c['id'] for c in a['assessment']]==[c['id'] for c in p['cards'] if c['id'] in {r['id'] for r in s['chosen']}]
    for anchor in t.ANCHORS:
        near=[q for q in s['chosen'] if q['status']=='near' and q['assigned_anchor']==anchor]
        assert len(near)<=t.MAX_NEAR
        assert all(t.MIN_DIFF<=q['distances'][str(anchor)]['distance']<=t.RADIUS for q in near)


def test_matched_native_scores_do_not_count_an_oracle_as_transfer():
    d=t._read(t.RESULT);a=d['scores']['all']
    assert d['protocol_sha256']==t._hash(t.PLAN)
    assert not d['authorize_selector']
    assert a['fully_matched']==d['releases']==8
    assert (a['entry_powered'],a['whole_powered'],a['focused_powered'],a['oracle_union'])==(7,6,7,7)
    assert a['entry_actual_matched_misses']==1
    assert [r['id'] for r in d['rows'] if r['regressed']]==[12763]
    assert all(q['matched_all'] and not q['power_gain_vs_entry'] for q in d['rows'])
    assert d['tapes']=={k:t._hash(t.ROOT/(k+'.json.gz')) for k in t.BANKS}
