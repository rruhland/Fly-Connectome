import numpy as np
from scripts.experimental import tt775_online_clock as C, tt772_competing_risk as B
from scripts.experimental.tt4_transfer_trial import _read,_hash


def test_competing_causes_are_signed_and_cannot_see_awards_preemptively():
    m = B.Memory('carry')
    k = dict(r=.08,depth=3.5,width=.32)
    state = m.state()
    y = m.likelihood(k)
    assert np.all(y[1]>=y[0]) and np.all(y[2]>=y[0])
    j = m.action(k)
    assert m.state()==state
    m.observe(k,j,True)
    m.observe(k,j,False)
    assert m.n==[1,1] and m.state()!=state
    assert B.Memory('carry',m.state()).state()==m.state()


def test_optical_lag_teacher_uses_later_incoming_only():
    x = [0.,-1.34,.9,.2,-3.,.4]
    assert C.H.target(6,x) is None
    assert C.H.target(9,None) is None
    assert C.H.target(12,[0.,-1.12,.9,.2,-3.,.4]) is None
    assert C.H.target(15,[0.,-1.35,.9,.2,3.,.4]) is None
    assert np.isclose(C.H.target(15,x),9.+.19*20)


def test_lag_handoff_and_error_weight_are_exact():
    a,b,p = C.Memory('carry'),C.Memory('carry'),C.Memory('positive')
    x = [0.,-.86,.92,.2,-2.95,1.1]
    e = dict(clock=dict(x=x,target=15.))
    pred = a.predict(x)
    assert not pred[1]
    for _ in range(4):
        a.update(e,True)
    b.update(e,False)
    p.update(e,False)
    np.testing.assert_allclose(a.a,b.a)
    np.testing.assert_allclose(a.b,b.b)
    assert a.predict(x)[1] and b.predict(x)[1]
    assert p.predict(x)==pred
    assert a.n==[0,4] and b.n==[1,0] and p.n==[0,0]
    clone = C.Memory('carry',a.state())
    assert clone.predict(x)==a.predict(x)
    clone.update(e,False)
    assert a.n==[0,4]


def test_reused_game_gets_own_memory_updates():
    a = _read(C.path('carry',0))
    r = _read(C.path('reset',0))
    p = _read(C.path('positive',0))
    assert a['protocol']==_hash(C.PLAN)
    assert a['trace']==r['trace'] and a['start']==r['start']
    assert r['donor']=='carry' and r['source']==_hash(C.path('carry',0))
    assert p['end']['n'][0]==0 and a['end']['n'][0]==1
    assert a['end']==_read(C.path('carry',1))['start']
    assert r['start']==_read(C.path('reset',1))['start']


def test_long_games_match_native_command_reissue_and_memory_chain():
    from pathlib import Path
    from scripts.experimental.tt19_view_full_game import digest_json
    for i,score in ((4,105),(18,159)):
        proof = _read(C.ROOT/f'witness-{i:02}.json.gz')
        z = _read(C.path('carry',i))
        g = _read(C.ROOT/'live-18.json.gz') if i==18 else z
        for result in (proof,g):
            assert all(_hash(Path(f))==h for f,h in result.get('pins',{}).items())
        assert g['complete'] and g['returns']==proof['returns']==proof['replies']==score
        assert g['trace']==z['trace'] and g['start']==z['start']==_read(C.path('carry',i-1))['end']
        assert g['end']==z['end']==_read(C.path('carry',i+1))['start']
        assert proof['assigned']==_read(C.PLAN)['deck']['assessment'][i]['id']
        p, = proof['points']
        pt, = g['points']
        assert p['controls']==len(pt['actions']) and p['stats']['reason']=='own_half'
        for key in ('events','placements','actions'):
            assert p[key+'_sha256']==digest_json(pt[key])
        c = p['clearance']
        assert c['clear'] and not c['penetration_samples'] and c['native_steps_and_final']==proof['samples']
        assert min(c[s]['signed_m'] for s in ('nearest','terminal_state'))>0


def test_faults_change_the_choice_on_identical_history():
    from scripts.experimental.tt775_attribution import example
    early,late = _read(C.ROOT/'attribution.json')['examples']
    assert early==example(4,0) and late==example(18,5)
    assert early['reset']<14<=early['variants']['positive']['pred']
    assert late['matched_controls']==45872
    assert late['variants']['positive']['pred']<14<=min(late['without_each_fault'])
    assert late['variants']['carry']['n']==[18,457]
    assert late['variants']['uniform']['use'] and late['variants']['carry']['use']
    assert late['contrast']['paid']==[True,False]
