"""CL1477. Different command and image delivery times within one table session."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import timed_intercept as timed
from .timed_intercept import bench

ROOT = Path('artifacts/cl1477_queue_change')
OFFSET = 6
SCHEDULE = ((1,1),)*2+((2,3),)*2+((3,0),)*2+((1,1),)*2


class Rally(timed.Rally):
    def __init__(self,*args):
        super().__init__(*args)
        self.schedules = iter(SCHEDULE)

    def begin(self,sign):
        super().begin(sign)
        self.channel = bench.Delivery(*next(self.schedules))


def check(arm,data,deck,ready):
    from scripts.experimental import tt462_streak_witness as feed
    assert data['feeds_sha256']==bench.prior.digest(feed.motor.G.FEEDS)
    agent = bench.game.player(arm,data['role'])
    stride,lo,hi = agent.player.bank.limits[:,:5]
    assert len(data['games'])==len(SCHEDULE)
    for i,(g,(age,lag)) in enumerate(zip(data['games'],SCHEDULE,strict=True)):
        agent.begin((-1,1)[i%2])
        for k,p in enumerate(g['points']):
            assert (p['card'],p['shot'])==feed.required_serve(deck,i+OFFSET,k)
            agent.point()
            ref = np.array(ready[:5])
            paid = {e['step'] for e in p['events'] if e['kind']=='legal_return' and e['side']==1}
            pending = [np.zeros(5)]*lag
            for j,((receipt,x,q,r),u) in enumerate(zip(p['obs'],p['actions'],strict=True)):
                assert receipt==(j in paid)
                np.testing.assert_array_equal(r,ref)
                cmd = agent.step(receipt,x,np.asarray(q),ref)
                pending.append(agent.channel.commands[-1][1] if lag else cmd)
                np.testing.assert_array_equal(cmd,pending[j])
                np.testing.assert_array_equal(u,np.r_[cmd,0.])
                if agent.active and not agent.recovering:
                    assert agent.player.track[-1]==(p['obs'][j-age][1] if j>=age else None)
                ref = np.clip(ref+stride*cmd,lo,hi)
        assert g['requests']==agent.requests and g['history']==agent.player.memory.n


def run(slot):
    from scripts.experimental import tt462_streak_match as feed
    original = feed.serve
    deck_for = bench.game.deck_for
    def serve(plan,stream,index):
        return original(full,stream+OFFSET,index)
    def subset(files):
        nonlocal full
        full = deck_for(files)
        return dict(full,assessment=full['assessment'][OFFSET:OFFSET+len(SCHEDULE)])
    full = None
    with (patch.multiple(bench,ROOT=ROOT,N=len(SCHEDULE),check=check,
                         DELAYS=dict.fromkeys(timed.MODES,SCHEDULE[0])),
          patch.object(bench.game,'deck_for',subset),patch.object(feed,'serve',serve)):
        bench.run(slot,Rally,(Path(timed.__file__),Path(__file__)))


if __name__=='__main__':
    run(int(sys.argv[1]))
