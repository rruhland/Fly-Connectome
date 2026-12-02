from scripts.experimental import tt284_protected_backup as t
from scripts.experimental.tt284_protected_report import paired, stats
from scripts.experimental.tt4_transfer_trial import _read


def test_source_protected_search_preserves_reject_and_earns_original_branch():
    a,b=(_read(t.ROOT/f'source-{role}.json.gz') for role in ('before','after'))
    old=_read(t.first.ROOT/'incumbent.json.gz')
    prior={c['id']:r for c,r in zip(old['cards'],old['rows'],strict=True)}
    for c,row in zip(a['cards'],a['rows'],strict=True):
        assert t.BASE.exact_controls(row,prior[c['id']])
        assert not any(z['accepted'] for z in row['tt284']['tries'])
    section={r['id']:r for r in paired(a,b)}
    miss=section[7113]
    assert miss['near']==[0,0] and miss['at_first_different_command'] is None
    good=section[4227]
    assert good['near']==[0,2] and good['at_first_different_command']==good['first_accept']==64
    opt=good['actual_accepts'][0]
    assert opt['stock']['contact_trials']==5 and opt['stock']['legal_trials']==0
    assert opt['backup']['contact_trials']==13 and opt['backup']['legal_trials']==1
    assert opt['backup']['chosen']=='refine' and opt['backup']['robust']==0
    assert good['matches'][0]['paid']==[False,True]


def test_sealed_disjoint_unfiltered_full_point_releases_and_finite_meter():
    p=t.checked()
    cards=p['assessment']
    assert len(cards)==len({c['id'] for c in cards})==12
    assert len({c[k] for c in cards for k in ('seed','reply_seed')})==24
    assert all('atlas_stratum' not in c for c in cards)
    assert not {c['id'] for c in cards}&(set(t.KNOWN)|set(t.PRESERVE))
    assert p['held_cap']==240
    assert p['meter']['trials_per_receive']==1
    assert p['meter']['attempt_limit']==4 and p['meter']['max_candidates']==128
    for k,d in p['diagnostic'].items():
        assert _read(t.ROOT/f'{k}-plan.json')['assessment']==d['assessment']


def test_measured_cost_and_candidate_budget_cover_both_source_roles():
    for role in ('before','after'):
        out=_read(t.ROOT/f'source-{role}.json.gz')
        metered=stats(out)
        assert metered['backup_attempts']==2 and metered['backup_cpu_s']>0.
        assert metered['backup_candidates']<=2*t.MAX_CANDIDATES
        assert metered['backup_cpu_s']<metered['total_cpu_s']
        assert metered['backup_accepts']==int(role=='after')
