import numpy as np

from scripts.experimental import tt507_paid_phase_course as t,tt507_phase_transfer as exam
from scripts.experimental.tt4_transfer_trial import _hash,_read


def test_unchanged_pupil_architecture_and_frozen_phase_schedule():
    a=t.phase.Player('phased');b=t.Expanded('phased');b.BLOCK=0
    q=np.asarray(_read(t.STOCK.source.PLAN)['ready']);ref=q.copy();stride=np.array([.08666666666666667]*5+[.06666666666666667]);
    lo=np.full(6,-3.);hi=np.full(6,3.)
    for tick in range(20):
        x=np.array([.13,-.1-.051*tick,1.126,.31,-3.7,.4]);
        u=a.command(x,q,ref,stride,lo,hi);_,_,_,_,target=b.inputs(x,q,ref)
        v=t.limited(target,ref,stride,lo,hi);assert np.array_equal(u,v)
        ref=ref+stride*u;q=.82*q+.18*ref
    assert [t.teaches('pupil_first',i) for i in range(5)]==[False,True,False,True,False]
    assert [t.teaches('mentor_first',i) for i in range(5)]==[True,False,True,True,False]


def test_fresh_assignments_are_distinct_and_full_retention_panel_fixed():
    p=t.seal();a={r['id'] for c in p['cohorts'] for r in c};b={q['id'] for q in p['assessment']};c=set(p['continuation_ids']);
    assert len(a)==18 and len(b)==16 and len(c)==32
    assert not (a&b or a&c or b&c) and all(i%16==10 for i in a|b|c)
    assert all(sum(r['exposure']=='lateral' for r in v)==4 for v in p['cohorts'])
    assert p['middle_n']==8 and len(p['protected'])==6
    assert len(exam.jobs())==47


def test_checkpoint_append_respects_actual_precontact_paid_teacher_clocks():
    p=t.seal()
    for k in range(1,4):
        if not t.block_credit(k).exists():continue
        source=_read(t.block_tape(k));credit=_read(t.block_credit(k));A,B=t.arrays(k-1),t.arrays(k)
        assert credit['physical']==_hash(t.block_tape(k)) and credit['checkpoint']==_hash(t.checkpoint(k))
        assert all(np.array_equal(x,y[:len(x)]) for x,y in zip(A,B,strict=True))
        assert len(B[0])-len(A[0])==credit['added']
        assert all(0<=j<5 for j in B[2][len(A[2]):]) and len(source['rows'])==len(p['cohorts'][k-1])
        G={r['id']:r for r in credit['ledger']}
        for q in source['rows']:
            grades,uncredited=t.audit(q);C=q['record']['public'];T=G[q['id']];chosen=set(T['positive_public_clocks']);
            assert T['unexplained_or_postreceive_teacher_clocks']==uncredited
            for v in grades:
                if not v['legal']:assert not (chosen&set(v['claim']))
            assert all(C[k]['actual_owned'] and C[k]['opponent_x'][4]<-.9 for k in chosen)


def test_full_report_separates_retention_and_verified_exact_opening_regression():
    if not exam.OUT.exists():return
    d=_read(exam.OUT);N=d['total'];P=d['prior'];
    assert (N['original']['returns'],N['after18']['returns'])==(105,69)
    assert N['after18']['complete']==N['original']['complete']==16
    assert d['matched']['after18']['new']==0 and d['matched']['after18']['lost']==2
    assert P['after18']['returns']==45 and P['after18']['noted_powered']==44 and P['after18']['won_points']==1
    for name,scope,scores,legal in [('exact-held-witness','13066',[3,15],[True,True]),
                                   ('exact-held-regression','4474',[3,0],[True,False])]:
        f=exam.ROOT/f'{name}.json';
        if not f.exists():continue
        z=_read(f);assert z['clear'] and z['transfer']==_hash(exam.OUT) and str(z['comparison']['id'])==scope
        assert [z['independent'][k]['returns'] for k in ('original','after18')]==scores
        assert z['comparison']['same']['after18'][0]['legal']==legal
