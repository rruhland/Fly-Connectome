import numpy as np
from scripts.continual import live_consensus as job,earned_vote_trials as source


def test_frozen_command_matches_heldout_votes():
    from scripts.experimental import tt1065_rotary_transfer as body
    p = job.Player(body.Arm(),'frozen')
    n = 0
    for slot in (0,1):
        data = source._read(source.ROOT/f'trial-{slot}.json.gz')
        for logged,(_,r,s) in zip(data['rows'],source.inputs(set(),slot,set()),strict=True):
            assert r['id']==logged['id']
            t = r['req']['tick']
            _,x,q,ref = r['obs'][t]
            q,ref = np.asarray(q),np.asarray(ref)
            p.cue(dict(x=x,q=q,ref=ref),r['req']['sign'])
            stride,lo,hi = p.bank.limits[:,:5]
            cmds = []
            for i in range(46):
                u = p.command(x if not i else None,q,ref)
                ref = np.clip(ref+stride*u,lo,hi)
                cmds.append(u)
            idx = logged['ix'][source.ROLES.index('median')]
            np.testing.assert_array_equal(cmds,logged['u'][idx])
            assert p.memory.memory.n==0
            n += 1
    assert n==55


def test_replay_and_histories():
    d = job._read(job.ROOT/'results.json')
    assert all(job.digest(k)==v for k,v in d['pins'].items())
    for k in job.ROLES:
        g = d['stats'][k]
        assert len(g['scores'])==g['complete']==24
        assert sum(g['scores'])==g['total']==g['first'][2]+g['later'][2]
        assert g['scores'].count(0)==g['zeros']
        assert min(np.diff(g['histories']))>=0 and bool(g['histories'][-1])==(k!='frozen')
        assert all(p['count']==p['next'] for p in g['restarts'])
    for v in d['contrasts'].values():
        assert sum(v['halves'])==v['delta']
        assert v['without_best']==v['delta']-max(0,max(r['delta'] for r in v['rows']))
