from scripts.experimental import tt356_surprise_insert as t
from scripts.experimental import tt356_surprise_report as report
from scripts.experimental.tt4_transfer_trial import _hash, _read


def note(legal=0, chosen=None, tick=5):
    return dict(p=[.07,-1.7,1.12],legal_trials=legal,chosen=chosen,tick=tick)


def test_only_real_accepted_search_confers_thin_ordinary_credit():
    m=t.Local()
    assert m.stamp([])['reason']=='no_search'
    assert m.stamp([note()])['reason']=='one_weak'
    assert m.stamp([note(3),note(0,[1.])])['reason']=='two_weak'
    s=m.stamp([note(3,[1.]),note(),note(3,[1.],8)])
    assert s['reason']=='early_accepted' and not s['normal_credit'] and s['found']==[5,5]


def test_public_misses_advance_plasticity_not_motor_credit():
    m=t.Local();good=[note(2,[1.])]
    seed=m.digest()
    for paid in (True,False,True,False):m.append(dict(**m.stamp(good),paid=paid))
    assert m.digest()!=seed
    s=m.stamp(good)
    assert s['reason']=='recent_misses' and s['normal_credit'] and s['history_before']==[True,False,True,False]
    for _ in range(3):m.append(dict(**m.stamp(good),paid=True))
    assert m.stamp(good)['reason']=='early_accepted'


def test_report_distinguishes_signed_actual_actions_from_numeric_equality():
    a=dict(actions=[[0.,1.],[-0.,2.]])
    b=dict(actions=[[0.,1.],[0.,2.]])
    assert report.first_diff(a,b)==1
    assert report.first_diff(a,a) is None
    assert report.first_diff(a,dict(actions=a['actions'][:1]))==1


def test_sealed_fresh_role_disjoint_and_real_preflight_counts():
    p=t.seal()
    prior={v['id'] for d in [p['practice'],*p['assessments'].values()] for v in d['assessment']}
    fresh={v['id'] for v in p['fresh_unopened']['assessment']}
    assert len(fresh)==6 and not fresh&prior
    assert t._read(t.ROOT/'practice-plan.json')['parent']==_hash(t.PLAN)
    q=p['archive_preflight']
    assert len(q)==29 and sum(v['paid'] for v in q)==24
    assert sum(v['original'] for v in q)==120 and sum(v['model_thin'] for v in q)==59


def test_completed_native_comparison_keeps_exact_receipts_and_does_not_open_reserve():
    d=_read(t.ROOT/'results.json')
    assert d['protocol_sha256']==_hash(t.PLAN)
    assert not d['promotion_gate']['passed'] and not (t.ROOT/'fresh-plan.json').exists()
    p=d['cohorts']['practice_retained']['credit']
    assert p['genuinely_new']==124 and p['exact_retained']==644
    assert p['classes']['two_weak']['observed_high_paid_answered']==9
    assert p['classes']['recent_misses']['all_written']==0
    for phase,common in [('ordinary',20),('later',12)]:
        r=d['comparisons'][phase+'_relative_fifo']
        assert r['exact']==r['strict_exact']==common
        assert not r['strong_gain'] and not r['strong_loss']
    assert d['cohorts']['ordinary_retained']['endings']=={'point':6}
    assert d['cohorts']['ordinary_retained']['own']==[9,9,6,4,4,0]
