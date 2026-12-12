from pathlib import Path

from scripts.experimental import tt786_fresh_clock as M, tt786_audit as A
from scripts.experimental.tt4_transfer_trial import _read,_hash
from scripts.experimental.tt19_view_full_game import digest_json


def test_preassignment_and_live_memory():
    p = _read(M.PLAN)
    d = p['deck']
    ids = [g['id'] for g in d['assessment']]+d['continuation_ids']
    assert len(set(ids))==len(set(d['fingerprints'].values()))==40
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    assert p['start']==_read(M.WARM)['end']
    assert p['start']['n']==[48,1628]
    state = p['start']
    for i in range(3):
        f,g = M.resolve('carry',i)
        assert f==M.path('carry',i) and not g['donor']
        assert g['start']==state and g['trace'][0]['digest']==digest_json(state)
        assert g['points'][-1]['reason']=='arm_fault'
        state = g['end']
    assert state['n']==[51,1781]


def test_locked_freezes_the_same_initial_predictor():
    p = _read(M.PLAN)
    a,b = M.memory('locked',p),M.memory('carry',p)
    e = _read(M.path('carry',0))['trace'][0]
    assert a.predict(e['clock']['x'])==b.predict(e['clock']['x'])
    for legal in (True,False):
        a.update(e,legal)
        b.update(e,legal)
    assert a.state()==p['start'] and b.n==[49,1629]


def test_fresh_148_replay_uses_live_commands():
    v = _read(M.ROOT/'verified-02.json')
    proof = _read(M.ROOT/v['witness'])
    for z in (v,proof):
        assert all(_hash(Path(k))==h for k,h in z['pins'].items())
        assert z['returns']==z['replies']==148
    f,g = M.resolve('carry',2)
    assert v['assigned']==_read(M.PLAN)['deck']['assessment'][2]['id']==4393
    assert proof['source']==_hash(f)
    assert len(g['points'])==len(proof['points'])==1
    p = proof['points'][0]
    for k in ('events','placements','actions'):
        assert p[k+'_sha256']==digest_json(g['points'][0][k])
    assert p['controls']==14289 and p['clearance']['native_steps_and_final']==114312
    assert p['clearance']['clear'] and p['clearance']['penetration_samples']==0
    assert p['clearance']['nearest']['signed_m']>.0147


def test_reply_interval_is_weighted_by_legal_returns():
    a = A.replies([0,1,9],[0,0,9])
    assert a['rate']==.9 and a['bootstrap95']==[0.,1.]
    assert A.replies([0],[0])['rate'] is None


def test_sealed_online_result_and_continuations():
    s = _read(M.ROOT/'summary.json')
    assert s['protocol']==_hash(M.PLAN) and s['audit']==_hash(Path(A.__file__))
    assert not s['panel_pass'] and s['opponent_target'] and not s['acceleration']
    d = _read(M.PLAN)['deck']
    a = s['results']['carry']
    assert a['counts']['live']==len(a['scores'])==24
    assert a['end']==[72,2459] and a['counts']['faults']==24
    assert a['total']==831 and a['median']==17.5 and a['zeros']==1
    assert a['counts']['answers']==830 and a['coverage']['unique']==855
    assert a['scores']==s['results']['cold']['scores']==s['results']['locked']['scores']
    assert all(r['openings']==a['openings'] for r in s['results'].values())
    for role,r in s['results'].items():
        assert r['files']==[_hash(M.path(role,i)) for i in range(24)]
    for index,expected in ((12,[(0,0),(0,65)]),(23,[(0,8),(8,10)])):
        _,g = M.resolve('carry',index)
        assert [(p['opening_count'],p['closing_count']) for p in g['points']]==expected
        assert M.S.match.verify_stream(g,d,index)==expected[-1][1]
