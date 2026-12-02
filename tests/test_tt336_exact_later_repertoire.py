from scripts.experimental import tt336_exact_later_repertoire as t
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_deficit_resolution_excludes_joint_reserves_and_other_intervention():
    p=t.checked()
    assert tuple((q['release'],q['leg']) for q in p['cases'])==(
        (10027,4),(11302,8),(7751,6),(4213,3),(8030,7))
    assert sorted(q['allocation'] for q in p['cases'][:4])==[q['allocation'] for q in p['cases'][:4]]
    assert all(q['cap']==2*q['leg']+3 for q in p['cases'])
    assert p['immutable_pins'][str(t.CENSUS)]==_hash(t.CENSUS)


def test_actual_audit_retains_every_branch_and_only_conditional_diverse_attempts():
    p=t.checked()
    e=_read(t.ROOT/'results.json')
    assert e['plan_sha256']==_hash(t.PLAN) and e['complete']
    observations=e['observations']
    by={(r['id'],r['leg'],r['role']):r for r in observations}
    for c in p['cases']:
        k=(c['release'],c['leg'])
        m=by[(*k,'mixed')]
        assert bool(by.get((*k,'diverse')))==(m['assigned']=='untouched' and m['exact_target'] and not m['at_least_one_changed_candidate'])
        for a in [r for r in observations if (r['id'],r['leg'])==k]:
            assert not a['exact_target'] or (a['exact_prev_award'] and a['observed_target_sha256']==c['expect'])
            assert not a['paid'] or a['actual_touch'] is not None


def test_actual_deep_middle_is_not_the_same_as_upstream_primary_label():
    q=_read(t.ROOT/'physical-audit.json.gz')
    assert q['results_sha256']==_hash(t.ROOT/'results.json')
    r=q['output_rows']
    assert len(r)==9 and all(v['matched'] and not v['eligible_far_failures'] for v in r)
    assert {v['id'] for v in r if v['past_plane_middle']}=={11302,4213}
    assert all(v['changed_controls']==0 and not v['receiving_touch'] for v in r if v['past_plane_middle'])
    assert {v['id'] for v in r if v['phase']=='untouched' and v['changed_controls']}=={10027,7751}
    assert [(v['id'],v['changed_controls'],v['paid'],v['powered_answer']) for v in r if v['phase']=='paid_control']==[(8030,11,True,True)]
    assert q['native_positive_control']['id']==8030
