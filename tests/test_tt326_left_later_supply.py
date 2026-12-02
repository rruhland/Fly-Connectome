from pathlib import Path

from scripts.experimental import tt326_supported_left_course as t
from scripts.experimental import tt326_common_reply as common
from scripts.experimental import tt326_common_full as full
from scripts.experimental import tt326_middle_low_anchors as middle
from scripts.experimental import tt326_training_report as report
from scripts.experimental.tt19_view_full_game import digest_json
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_sealed_identity_and_original_fallback_budget():
    p=t.checked()
    assert len(p['fresh'])==8 and all(c['id']%16==8 for c in p['fresh'])
    denied={c['id'] for c in p['practice']}
    denied.update(c['id'] for role in p['assessment'].values() for c in role['assessment'])
    assert not denied.intersection(c['id'] for c in p['fresh'])
    digest=lambda x:digest_json({k:v for k,v in x.items() if k!='id'})
    locked=[p['shots'],*(a['shots'] for a in p['assessment'].values())]
    existing={digest(x) for a in locked for x in a.values()}
    assert not existing.intersection(digest(x) for x in p['fresh_shots'].values())
    for c in p['practice'][:2]:
        assert t.composite(c,0)==t.old.FIRST.menu(c,0)
        assert t.composite_mixed_assess(c,0)==t.old.ORDINARY(c,0)
        for i in range(1,12):
            r=t.composite(c,i);normal=t.old.ORDINARY(c,i)
            assert r==t.composite(c,i) and len(r)==len(normal)
            assert r[3:]==normal[3:]
            if t.old.mode(c,i)=='left':
                assert len({v['stratum'] for v in r[:3]})==3
                assert all(v['target'][0]<=-.24 for v in r[:3])


def test_physically_real_commission_reaches_three_bands_without_dropping_ineligible_start():
    calibration=_read(t.CAL);fresh=_read(t.TEST)
    assert all(f['protocol']==_hash(t.PLAN) and f['result']['opens'] for f in (calibration,fresh))
    assert len(fresh['rows'])==16
    old,new=fresh['result']['observations'].values()
    assert (old['observations'],new['observations'])==(8,8)
    assert (old['genuine_feed'],new['genuine_feed'])==(7,7)
    assert (old['left_shaped'],new['left_shaped'])==(1,5)
    assert (old['strict_true_low_left'],new['strict_true_low_left'])==(0,2)
    assert len({r[1] for r in fresh['result']['actual_varied_attained']})==3
    for i in range(0,16,2):
        a,b=fresh['rows'][i:i+2]
        assert a['id']==b['id'] and a['previous_own_award']==b['previous_own_award']
        if a['previous_own_award']:
            assert a['exact_initial']==b['exact_initial'] and a['later'] and b['later']


def test_threshold_requires_real_transition_and_gate_is_not_a_ranking():
    opp=dict(offers=4,starts=[11,22,33],paid=2)
    practice={'exposed':{'left':dict(opp),'right':dict(opp)}}
    exams={'ordinary':{k:{'median':5} for k in report.ROLES}}
    unchanged=dict(lost_exact_paid=[],rescue=[],true_low_answered_count={'control_true_low_answered':2,'new_true_low_answered':2})
    changed=dict(unchanged,rescue=[11])
    pair={s:{'entry':dict(unchanged),'whole':dict(changed)} for s in report.WINGS}
    assert report.promotion(practice,exams,pair)['open_mixed']
    pair['left']['entry']['lost_exact_paid']=[22]
    assert not report.promotion(practice,exams,pair)['open_mixed']
    pair['left']['entry']['lost_exact_paid']=[]
    practice['exposed']['right']['paid']=1
    assert not report.promotion(practice,exams,pair)['open_mixed']


def test_archived_control_has_all_exact_starts_and_auditable_middle_low_geometry():
    p=t.checked()
    exp=p['assessment']['ordinary']
    a=_read(report.ARCH)
    by_id={r['id']:{q['leg']:q.get('xyz') for q in r['requests'] if q['delivery']} for r in a['games']}
    q=Path(t.old.checked()['baselines']['ordinary']['entry'])
    d=report.load(q,exp['assessment'],exp['shots'],'ordinary',by_id,t.old.SOURCE)
    s=report.phase_summary(d)
    assert s['n']==8 and s['own']==75
    assert s['counters']['physical_primary_unknown']==0
    assert any(k[0]=='middle_low' and k[2]!=0 for k in s['primary_spatial'])


def test_paid_low_is_not_broad_left_and_training_points_do_not_repeat():
    p=t.checked(); f=t.ROOT/'live.json.gz'; end=_read(t.GATE)
    assert end['tape']==_hash(f) and end['npy']==_hash(t.g.weights(f)) and end['complete_n']==12
    finished=report.load(f,p['practice'],p['shots'],'live')
    assert len({r['id'] for r in finished})==12
    assert sum(r['own'] for r in finished)==76
    deep=[(r['id'],q['leg']) for r in finished for q in r['receipts']
          if q['leg'] and q['paid'] and q['strict_contact']=='left']
    assert deep==[(9287,6),(9287,7)]
    assert report.turnover(finished)['retained_fragments']['later_strict_low_left']==9
    assert report.phase_summary(finished)['exposed']['left']['paid']==29


def test_submitted_endpoint_shape_and_restarted_prefix():
    r=_read(t.ROOT/'results.json'); v=_read(t.ROOT/'assessment-resume.json')
    assert r['protocol']==_hash(t.PLAN) and v['sealed_protocol']==r['protocol']
    q=_read(t.ROOT/'right-trained.json.gz')
    k=v['resume_from_assessed_rows']
    assert [digest_json([o['actions'],o['events']]) for o in q['rows'][:k]]==v['prefix_control_event_hashes']
    for a,n in (('right',16),('left',6),('ordinary',8)):
        assert all(r['exams'][a][b]['n']==n for b in report.ROLES)
        assert all(r['paired'][a][b]['common_exact_opening']==n for b in ('entry','whole'))
    assert r['open_mixed']==r['qualifications']['open_mixed']
    assert not r['open_mixed']
    assert len(r['archived_allocation_overlap']['right__left']['shared_raw_ids'])==5
    audit=_read(report.exact_native.OUT)
    assert audit['complete'] and len(audit['roles']['standard']['games'])==12
    assert len(audit['roles']['ordinary_whole']['games'])==8
    ca=audit['roles']['mixture_cad']['games'][0]
    assert ca['id']==9287 and ca['clearance']['samples']>10000 and ca['clearance']['penetration_samples']==0


def test_common_reply_fixed_invitation_independent_of_new_outcome():
    p=_read(common.PLAN)
    assert p['cap']==4 and p['closed_diagnostics'] and p['pins'][str(common.reference())]==_hash(common.reference())
    assert [v['id'] for v in p['assessment']]==[q['id'] for q in p['all_archived_invitations'] if q['physical_second_possible']][:4]
    assert p['rejected_initial_trigger']['count_official']
    d=_read(common.ROOT/'results.json')
    assert d['plan']==_hash(common.PLAN) and d['actually_compared']==4
    assert d['matched_second_payment']=={'paid/paid':3,'fault/paid':1}
    for r in d['rows']:
        assert r['matched_prefix_tick']>100 and r['exact_prefix_controls'] and r['exact_prefix_events']
        assert r['exact_actual_next_ball'] and not any(q['eligible_but_far_did_not_deliver'] for q in r['branches'])
    rescue=next(r for r in d['rows'] if r['id']==14113)
    assert rescue['branches'][1]['first_control_difference']==160
    assert all(q['contact_center'][2]<1 for q in rescue['branches'])


def test_full_native_answer_and_no_permanent_switch_gain():
    f=full.ROOT/'mixed.json.gz'; d=_read(full.ROOT/'results.json')
    assert d['plan']==_hash(full.PLAN) and d['source']==_hash(f)
    assert [v['entry_score'][0] for v in d['score_ledger']]==[29,1,9,5]
    assert [v['switched_score'][0] for v in d['score_ledger']]==[12,9,2,4]
    n=d['native_short_reply_witness']
    assert n['id']==14113 and n['legal_third_receipt'] and n['official_score']==[2,3]
    assert n['actual_events_digest']==digest_json(n['native_events'])
    assert 0.97<n['paid_low_second'][2]<1.0
    fixture=_read(middle.OUT)
    assert fixture['counts']=={'paid_and_answered_at_actual_low_center':6,'untouched_complete_actual_low_middle':11}
    assert fixture['index_source']==_hash(middle.CENSUS)
