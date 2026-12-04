import numpy as np

from scripts.experimental import tt498_public_horizon as p,tt498_physical_course as course
from scripts.experimental.tt4_transfer_trial import _hash,_read


def test_forecast_horizons_use_only_embodied_current_command_and_history():
    d=_read(p.DATA)
    z=next(q for q in d['paired'] if q['stage']=='observed')
    a=p.load_state(z['origin']);b=p.fit(d,z['id'])
    u=p.predictions(a,b,[1.05,0.]);v=p.predictions(a,b,[-1.05,0.]);w=p.predictions(a,b)
    assert np.array_equal(u['learned'][0],v['learned'][0])
    assert np.array_equal(u['learned'][0],w['learned'][0])
    assert np.allclose(u['learned'][1][0],a['q'])
    assert np.max(abs(u['learned'][1]-v['learned'][1]))>.01
    assert not np.any(w['learned_delta'])
    assert not np.any(w['tt482_delta'])


def test_action_selection_abstains_at_no_support_or_no_material_advantage():
    def q(a,x):return dict(action=a,estimate={'method':{'pay':x}})
    a,b,c=q(0,.53),q(1,.56),q(2,None)
    assert p.choose([a,b,c],'method') is a
    d=q(2,.63)
    assert p.choose([a,b,c,d],'method') is d
    assert not p.choose([q(0,None),d],'method')['action']


def test_more_accurate_absolute_pose_does_not_promote_zero_empirical_gain():
    p.seal();d=_read(p.OUT);r=d['split']['observed']
    assert d['protocol']==_hash(p.PLAN) and d['data']==_hash(p.DATA)
    assert r['coverage']['cur_command_parity']==r['coverage']['branch']==40
    k=r['body_error']['8']
    assert k['relative_learned']['rms']<k['relative_tt482']['rms']<k['relative_persistence']['rms']
    assert k['learned']['rms']>k['zero']['rms']
    assert r['totals']['learned']['new_powered']==0 and not d['advance']


def test_actual_new_deck_is_disjoint_and_declares_positive_drive_control():
    p0=course.seal()
    A,B=({z['id'] for z in p0['stages'][r]} for r in ('exam','practice'))
    assert len(A)==len(B)==12 and not A&B
    assert all(z%16==15 for z in A|B)
    assert all(a not in A|B for a in {x['id'] for x in _read(p.DATA)['factual']})
    assert [0.,1.05] in p0['directions'] and [0.,-1.05] in p0['directions']
    if not course.SCORE.exists():return
    s=_read(course.SCORE)
    assert s['physical']==_hash(course.EXAM)
    assert all(len(group['rows'])==len(A) and {q['id'] for q in group['rows']}==A for group in s['roles'].values())
    for group in s['roles'].values():
        assert group['no_feed']==sum(q['no_feed'] for q in group['rows'])
        assert all(not q['playable_zero'] or not q['no_feed'] for q in group['rows'])


def test_exact_native_proofs_do_not_equate_longer_games_with_identical_incoming_rescues():
    scout=course.ROOT/'native-practice-witness.json';exam=course.ROOT/'native-exam-witness.json'
    if not scout.exists() or not exam.exists():return
    a,b=_read(scout),_read(exam);
    assert all(q['cad_all_clear'] for q in a['rows']) and b['all_clear']
    assert any(g['grades']['raw']['legal'] and not g['grades']['chosen']['legal'] for g in a['rows'])
    assert any(not g['grades']['raw']['legal'] and g['grades']['chosen']['powered'] for g in a['rows'])
    assert b['comparison']['score']==[6,14]
    assert all(q['own_legal'][0] and q['own_legal'][1] for q in b['comparison']['same'])
    q=_read(course.ROOT/'native-paired-audit.json')['exam']['persistence']
    assert q['summary']['gained_exact']==0 and q['summary']['lost_exact']==1
    assert all(r['first_distinct_issued_cmd'] is None for r in q['cases'] if r['offers']==[0,0])
