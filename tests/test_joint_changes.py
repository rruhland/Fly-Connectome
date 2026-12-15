import numpy as np
from scripts.continual import joint_changes as agent,joint_score as score,joint_repeat as repeat


def test_write_restrictions():
    forecast = np.arange(30).reshape(5,6)
    practice = agent.tool.Practice(forecast,np.zeros((5,5),int))
    for mode in agent.ROLES:
        p = agent.Player(None,None,practice,mode)
        for y in (0,1):
            p.pending = np.ones((6,2)),np.zeros(6),np.eye(3)*.7+.1
            p.write(np.ones(6),y)
            assert p.pending is None
        assert p.surface.n==dict(reset=0,always=0,tool=0,wins=1,faults=1).get(mode,2)
        np.testing.assert_allclose(sum(p.tool.prob),1.)
        if mode in ('reset','surface','informed'):
            np.testing.assert_allclose(p.tool.prob,[1/3]*3)


def test_remove_both_signs_of_a_launch():
    def row(k,win):
        y = [1,0] if win else [0,1]
        n = len(agent.ROLES)
        return dict(launch=k,award=y+[0]*(n-2),stable=[False]*n,hit=[True]*n,choice=[0]*n)
    a = score.summarize([[row(1,True),row(2,False)],[row(1,True)]])
    assert a['reset']['margin']==-1 and a['reset']['saved']==2


def test_joint_results():
    for study in (score,repeat):
        d = study.report()
        assert d==score._read(study.ROOT/'results.json')
        assert d['earliest']>0
        for groups in d['scores'].values():
            for g in groups:
                for v in g.values():
                    assert v['legal']+v['saved']-v['lost']==g['full']['legal']
                    assert v['stable']<=v['legal']<=v['hit']
