from scripts.experimental import tt153_fresh_factorial as fresh
from scripts.experimental import tt153_memory_factorial as factorial
from scripts.experimental import tt153_memory_trace as trace


def test_exact_chronological_factoring():
    original, dropped, shared, learned, before, after = factorial.split()
    assert (len(original), len(dropped), len(shared), len(learned)) == (768, 29, 739, 29)
    assert (before, after) == (393, 394)
    for label, expected in [('add-only', original + learned), ('evict-only', shared)]:
        actual = factorial.load_rows(factorial.ROOT / f'{label}-bank.json')
        assert all(factorial.identical(a,b) for a,b in zip(actual,expected,strict=True))


def test_full_native_scores_and_same_incoming_landmarks():
    result = factorial._read(factorial.ROOT / 'summary.json')
    r = result['rows']
    assert result['postselected']
    assert [(r[k]['own'],r[k]['opponent']) for k in ('before','add-only','evict-only','after')] == [
        (17,18),(25,26),(67,68),(72,73)
    ]
    for variant, control, tick, own in [('add-only','before',1625,16),('evict-only','before',846,8),
                                        ('after','before',846,8),('evict-only','after',3955,41)]:
        c = r[variant]['comparisons'][control]
        assert c['first_changed'] == tick
        assert c['true_scores_when_same_native_prefix'] == own
        assert c['shared_arrivals']['outcomes'] == {'1_to_1':own+1}
    assert [m['slot'] for m in r['add-only']['first_raw_credit']['matches']] == [505]
    assert [m['slot'] for m in r['evict-only']['first_raw_credit_to_post']['matches']] == [325]


def test_first_divergence_search_ancestry_uses_no_new_paid_motion():
    d = {x['mode']:x for x in trace.study._read(trace.SOURCE)['rows']}
    assert all(x['controls']==847 for x in d.values())
    a,b,c = (d[k]['windows'][-1] for k in ('before','after','evict-only'))
    assert a['selected_lineage'][0]['kind']=='warm'
    assert a['lookup'][1]['matches'][0]['population']=='displaced-old'
    assert a['lookup'][1]['matches'][0]['slot']==27
    assert b==c
    assert b['selected_lineage'][0]['kind']=='sample'
    root=b['selected_lineage'][-1]['prior']['matches'][0]
    assert (root['population'],root['tag'],root['slot'])==('shared-old',"('live', 359, 4)",217)


def test_counterfactual_replays_and_presealed_gate():
    for k, own, far, samples in [('add-only',25,26,20390),('evict-only',67,68,51499)]:
        d=factorial._read(factorial.ROOT/f'{k}-replay.json')
        assert (d['own'],d['opponent'],d['launches'])==(own,far,1)
        assert d['clearance']['samples']==samples
        assert d['clearance']['penetration_samples']==0
        assert d['exact_random_draws'] and d['alternating']
    design=fresh._read(fresh.PLAN)
    assert design['practice']==fresh._read(fresh.prior.PLAN)['fresh']
    ids={c['id'] for c in design['practice']}
    assert len(ids)==24 and not (ids & set(design['excluded']))


def test_fresh_gate_keeps_matched_incoming_outcomes_separate():
    d=fresh._read(fresh.GATE)
    r=d['fresh']
    assert d['protocol']==fresh._hash(fresh.PLAN)
    assert d['advance'] and (r['delta']['sum'],r['delta']['better'],r['delta']['worse'])==(70,10,1)
    assert [(r[k]['own'],r[k]['opponent']) for k in ('before','after')]==[(112,136),(182,206)]
    assert r['matched']['outcomes']=={'1_to_1':73,'0_to_0':12}
    assert r['literal_rescue_games']==r['literal_loss_games']==0
