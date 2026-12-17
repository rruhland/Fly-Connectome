import numpy as np
from scripts.continual import experience_attention_score as score


def test_direction_and_inertia_after_one_outcome():
    k = np.array([0.,1.,.4,1.,-3.,.5,1.])
    d = np.tile([.1,-.01,.04,0.,1.],(46,1))
    for won in (True,False):
        for role in score.ROLES:
            mem = score.live.Episodes(role)
            assert not mem.read(k).any()
            mem.write(k,d,won)
            a = (1 if won else -1)
            sign = dict(signed=a,reverse=-a,fixed=0,blind=1)[role]
            np.testing.assert_allclose(mem.read(k),.5*sign*np.clip(d,-.24,.24),atol=1e-12)
            assert mem.n==int(role!='fixed')


def test_streaks_and_reward_coverage():
    d = score._read(score.ROOT/'results.json')
    assert all(score.digest(k)==v for k,v in d['pins'].items())
    assert score.assess(d['stats'],d['contrasts'])==d['decision']
    used = set(score.live.fit.load(set())[0][:,0])
    for i,k in enumerate(score.ROLES):
        games = score._read(score.ROOT/k/f'live-{i}.json.gz')['games']
        assert not used&{p['card']['id'] for g in games for p in g['points']}
        v = d['stats'][k]
        assert len(games)==24 and v['total']==sum(g['returns'] for g in games)
        for g in games:
            assert len(g['requests'])==1+g['returns']
            assert g['points'][-1]['reason']=='arm_fault'
            for p in g['points'][:-1]:
                assert p['reason']=='opponent_miss'
        log = d['updates'][k]
        assert log['wins']+log['faults']==len(log['log'])
        if k=='fixed':
            assert not log['log']
        else:
            assert log['faults']<=23 and log['wins']<=v['total']
            for r in log['log']:
                assert r['measurement']<r['issued']<=46 and r['unused']<=r['weight']
