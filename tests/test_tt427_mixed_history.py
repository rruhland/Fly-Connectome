from collections import Counter

import numpy as np

from scripts.experimental import tt427_mixed_history as t, tt427_mixed_report as report
from scripts.experimental.tt19_view_full_game import digest_json


def test_mixed_and_narrow_assignments_are_disjoint_complete_and_stratified():
    plan=t.seal(); raw=[]; seeds=[]; physical=[]
    for role,deck in plan['decks'].items():
        cards=deck['assessment']; shots=deck['shots']
        ids=[c['id'] for c in cards]
        assert len(ids)==t.N[role] and all(i%16==6 for i in ids)
        assert cards==t._read(t.ROOT/f'{role}-plan.json')['assessment']
        assert Counter(plan['opening_roster'][str(i)]['quartile'] for i in ids)=={q:len(ids)//4 for q in range(1,5)}
        raw.extend(ids)
        seeds.extend(c[key] for c in cards for key in ('seed','reply_seed'))
        physical.extend(digest_json({k:v for k,v in shots[str(i)].items() if k!='id'}) for i in ids)
    assert len(set(raw))==len(raw)==88
    assert len(set(seeds))==len(seeds)==176
    assert len(set(physical))==len(physical)==88


def test_inherited_corpus_recreates_real_checkpoint_without_assessment_releases():
    a,b,n,group=t.regenerate()
    assert n==10011 and len(group)==104
    assert a.shape==(167,167) and b.shape==(167,5)
    assert np.all(np.linalg.eigvalsh(a)>0)
    held={r['id'] for d in t.seal()['decks'].values() for r in d['assessment']}
    assert not (group&held)


def test_native_assisted_and_direct_receipts_are_separately_audited():
    p=t.seal()
    stage='practice-1'
    d=t._read(t.ROOT/(stage+'.json.gz'))
    counts,_=t.teaching_counts(d)
    a=report.summarize(stage,d,p)
    trial,info=report.verify_assessment('broad','entry',p,t.ENTRY)
    b=report.summarize('broad',trial,p)
    assert counts['actual_teacher_used_earned_powered']==25
    assert counts['actual_material_override']==30
    assert a['common']['answered']==27
    assert b['direct_command']['candidate_rollouts']==0
    assert b['common']['delivered']==b['common']['paid']+b['common']['touched_fault']+b['common']['untouched']
    assert info['readout_sha256']==t._hash(t.ENTRY)
    assert report.exact_transitions(trial,trial)['strict_changes']=={'opening_exact':24,'later_exact':9}


def test_all_four_online_updates_preserve_progression_and_genuine_paid_lessons():
    c=t._read(t.COURSE)
    assert c['protocol_sha256']==t._hash(t.PLAN) and c['full_course']
    assert c['actual_points']==48
    before=t._hash(t.ENTRY)
    n=10011
    for k,b in zip(t.BLOCKS,c['blocks'],strict=True):
        assert b['stage']==k and b['before']==before
        assert b['labels_prior']==n and b['added_rows']>0
        assert b['teacher_authority']['actual_teacher_used_earned_powered']>0
        assert len(b['scores'])==12
        target=t.ROOT/f'{k}-readout.npz'
        assert b['after']==t._hash(target)
        with np.load(t.ROOT/f'{k}-stats.npz') as stats, np.load(target) as model:
            assert np.allclose(stats['gram']@model['coef'],stats['rhs'],atol=1e-9,rtol=0)
        before=b['after']
        n+=b['added_rows']
        assert n==b['labels_after']
    assert n==13271 and c['endpoint_sha256']==before
