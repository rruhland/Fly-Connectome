from pathlib import Path
import pytest
from scripts.experimental import tt937_public_player as T
from scripts.experimental.tt4_transfer_trial import _hash,_read


def test_replayed_direct_controller():
    p,s = _read(T.PLAN),_read(T.ROOT/'summary.json')
    assert _hash(T.PLAN)==s['protocol']
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    agent = T.policy.OnlinePlayer()
    assert agent.checkpoint()['state']==_read(T.H.PLAN)['start']
    assert s['stats']['n']==sum(v['controls'] for v in s['records'])==2216
    for i,f in enumerate(p['cases']):
        g = _read(Path(f))
        saved = T.ROOT/f'after-{i:02}.json'
        assert _hash(saved)==s['files'][i]
        agent.restore(saved)
        assert agent.checkpoint()['state']==g['end']
        for j,pt in enumerate(g['points']):
            assert dict(i=i,j=j,controls=len(pt['actions']),events=T.digest_json(pt['events']),
                        n=len(pt['credit'])) in s['records']


def test_pending_outcomes(tmp_path):
    a = T.policy.OnlinePlayer()
    f = tmp_path/'checkpoint.json'
    a.save(f)
    a.on_return(-1)
    for fn in (a.begin_point,a.checkpoint,lambda:a.restore(f),lambda:a.on_return(-1)):
        with pytest.raises(RuntimeError):
            fn()
    a.on_arm_failure()
    with pytest.raises(RuntimeError):
        a.on_arm_failure()
    a.restore(f)
    with pytest.raises(ValueError):
        a.step([0]*5,[0]*6,[0]*6)
    assert a.checkpoint()==_read(f)


def test_saved_confirmation_endpoint():
    last = _read(T.H.ROOT/'carry-47.json.gz')
    s = _read(T.ROOT/'after_confirmation.json')
    assert s==dict(rule=_read(T.H.PLAN)['rule'],state=last['end'])
    assert T.policy.OnlinePlayer(s).checkpoint()==s


def test_lateral_teaching_limit():
    from scripts.experimental import tt938_lateral_lessons as A
    s = _read(A.ROOT/'summary.json')
    assert not s['advance'] and s['saved']==1
    assert all(_hash(Path(f))==v for f,v in _read(A.PLAN)['pins'].items())
    for i,r in enumerate(A.samples()):
        f = A.path(i)
        z = _read(f)
        assert s['files'][i]==_hash(f) and z['protocol']==_hash(A.PLAN)
        assert r['case']==z['case'] and z['replay']['commands']==A.digest_json(z['tape'])
        assert z['replay']['legal']==(z['case'] in s['wins'])
    assert len(s['wins'])==3


def test_online_choice_isolation():
    from scripts.experimental import tt939_online_difference as A
    s = _read(A.ROOT/'summary.json')
    assert s['protocol']==_hash(A.PLAN)
    assert all(_hash(Path(f))==v for f,v in _read(A.PLAN)['pins'].items())
    row, = s['results']
    assert row['v']['scores']==[80,1] and row['v']['matched'] and row['v']['i']==41
    assert (row['lessons'],row['wins'],len(row['removed']))==(75,73,16)
    assert not row['flipped']
    for v in row['rows'].values():
        for name in ('all','wins'):
            assert v[name]['paid'] and v[name]['diff']==[None,0]
        for name in ('none','faults'):
            assert not v[name]['paid'] and v[name]['diff']==[0,None]
