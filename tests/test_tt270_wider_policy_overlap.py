from scripts.experimental import tt270_wider_policy_overlap as t


def f(status, side, *, actual=None, answered=False):
    return dict(paid=status, touch=status, answered=answered, chosen=side,
                actual=actual or side, certified=actual!="contact_censored")


def test_no_practice_overlap_and_exact_reused_tt264_assignments():
    p=t.checked()
    assert p["assessment"]==t._read(t.parent.PLAN)["assessment"]
    assert p["measured_practice_overlap"]==[]
    v=[tuple(r) for r in p["held_release_fingerprints"].values()]
    assert len(v)==12 and len(set(v))==12 and all(len(x)==9 for x in v)


def test_actual_complement_requires_answered_opposite_wings_on_distinct_identical_receives():
    left=(101,0,"same-native-left")
    right=(201,0,"same-native-right")
    not_matched=(202,0,"a-different-trajectory")
    a={left:f(False,"left"),right:f(False,"right"),not_matched:f(True,"right",answered=True)}
    b={left:f(True,"left",answered=True),right:f(False,"right")}
    c={left:f(False,"left"),right:f(True,"right",answered=True)}
    x=t.exact_report(dict(entry=a,age0=b,age216=c),t.PRIMARY)
    assert x['n']==2 and x["signatures"]=={"010":1,"001":1}
    assert x["any_policy_pays"]==2
    assert t.complement(x)==[dict(left="age0",right="age216",left_release=101,right_release=201)]


def test_censored_or_unanswered_is_not_a_verified_complement():
    key=(101,0,"same")
    a=f(False,"left",actual="contact_censored")
    w=f(True,"left",actual="contact_censored",answered=True)
    x=t.exact_report({k:{key:v} for k,v in zip(t.PRIMARY,(a,w,a),strict=True)},t.PRIMARY)
    assert x["n"]==1 and x["disagreements"][0]["actual_sector"]=="unobserved"
    assert t.complement(x)==[] and not x['wing_disagreements']
    assert t.correlate([0,1],[1,1]) is None


def test_archived_actual_trajectory_intersections_reject_switching():
    d=t._read(t.OUT)
    main=d['primary_common']
    assert main['n']==14 and main['openings']==12 and main['later']==2
    assert main['signatures']=={'111':11,'101':2,'000':1}
    assert main['same_paid_counts']==[13,11,13] and main['any_policy_pays']==13
    assert d['screen_complementary']==[]
    assert d['pairwise']['entry_vs_age216']['signatures']=={'11':14,'00':1}
    wing=main['wing_disagreements']
    assert [(q['release'],q['actual_sector'],q['touched'],q['paid']) for q in wing]==[
        (11023,'right',[True,True,True],[True,False,True])
    ]
    assert [d['cohorts'][a]['native']['legal_deliveries'] for a in t.base.AGES]==[49,63]
    p,docs,native=t.actual_docs()
    for a in t.base.AGES:
        assert len(docs[a]['rows'])==len(native[a]['rows'])==12
        assert docs[a]['plan_sha256']==t._hash(t.PLAN)
        assert docs[a]['checkpoint_sha256']==t._hash(t.base.bank(t.ROOT/(a+'.json.gz')))
