from scripts.experimental import tt369_rejected_proposals as k


def idea(name, *, long=False, touch=False, y=0., loss=0., distance=.07, legal=False):
    return dict(goals_sha256=name,long=long,contact=touch,outgoing_y=y,
                cost=loss,distance=distance,legal=legal)


def test_ranking_does_not_override_nominal_legal_incumbent():
    m=idea('candidate',long=True,touch=True,y=4.,loss=-5.)
    assert k.choose([m],dict(legal_trials=2))==(None,'incumbent_had_nominal_legal')


def test_override_prefers_original_long_positive_contact_then_cost():
    short=idea('s',touch=True,y=6.,loss=-5.)
    backward=idea('b',long=True,touch=True,y=-2.,loss=-9.)
    slow=idea('l',long=True,touch=True,y=.9,loss=-3.)
    fast=idea('f',long=True,touch=True,y=3.1,loss=-2.)
    a,n=k.choose([short,backward,fast,slow],dict(legal_trials=0))
    assert a==slow and n=='long_positive_touch'


def test_no_contact_ranks_original_gap_without_generating_a_move():
    near=idea('n',distance=.04,loss=9.)
    far=idea('f',distance=.1,loss=8.)
    assert k.choose([far,near],dict(legal_trials=0))==(near,'geometry_only')
    assert k.choose([],dict(legal_trials=0))==(None,'no_measured_proposal')


def test_diagnostic_scope_has_two_distinct_untouched_misses_and_one_existing_pay():
    p=k.seal()
    assert [(q['id'],q['leg']) for q in p['cases']]==[(6908,13),(9836,1),(11100,6)]
    assert len(p['untouched_candidates_not_selected'])==4


def test_native_effect_keeps_real_contact_distinct_from_a_legal_save():
    from scripts.experimental.tt4_transfer_trial import _hash, _read
    data=_read(k.ROOT/'results.json'); audit=_read(k.ROOT/'diagnostics.json')
    assert data['complete'] and audit['native_outcome_sha256']==_hash(k.ROOT/'results.json')
    assert all(v['actual_input_same'] and v['prefix_signed'] for v in data['rows'])
    contact,gap,protected=audit['rows']
    assert contact['actual_changed_issued_controls']==36 and contact['changed_before_contact']==14
    assert contact['any_simulated_positive_contact']==0
    assert contact['actual_separation_frame']['velocity'][1]<-2.8
    assert not contact['actual_powered_answer'] and not gap['actual_contact_frame']
    assert gap['actual_changed_issued_controls']==28
    assert protected['actual_changed_issued_controls']==0 and protected['actual_powered_answer']
