import numpy as np
from scripts.continual import live_velocity_score as s


def test_stream_decisions():
    d = s._read(s.ROOT/'results.json')
    assert all(s.digest(k)==v for k,v in d['pins'].items())
    assert s.assess(d['pairs'])==d['decision']
    for k,p in d['pairs'].items():
        a,b = k.split('_')
        assert p==s.pairs(d['stats'][a]['scores'],d['stats'][b]['scores'])
    for k,v in d['updates'].items():
        rows = v['rows']
        assert len(rows)==d['stats'][k]['total']+16
        assert sum(r['legal'] for r in rows)==d['stats'][k]['total']
        assert all(r['factor']==s.SCHEDULE[r['i']//4] for r in rows)
        if k in ('reset','last','fixed'):
            for r in rows:
                np.testing.assert_allclose(abs(1.-r['factor']),r['error'][0],atol=1.e-12)


def test_public_velocity_channel():
    class Sink:
        def step(self,paid,x,q,ref):
            return x
    channel = object.__new__(s.study.InputChannel)
    channel.actor = Sink()
    packet = list(map(float,range(1,7)))
    for i in range(16):
        channel.index = i
        got = channel.step(False,packet,None,None)
        assert got[:3]==packet[:3]
        np.testing.assert_allclose(got[3:],np.arange(4,7)*s.SCHEDULE[i//4])
        assert channel.step(True,None,None,None) is None
    assert packet==[1.,2.,3.,4.,5.,6.]
