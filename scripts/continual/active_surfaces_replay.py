"""CL351. Public actions and a second native game with independently drawn feeds."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import active_surfaces as job,unassisted_replay as witness
from .active_surfaces import ROOT,ROLES,game,digest,_read,_write


def check(arm,data,deck,ready):
    from scripts.experimental import tt462_streak_witness as feed
    assert data['feeds_sha256']==digest(feed.motor.G.FEEDS)
    agent = job.player(arm,data['role'])
    stride,lo,hi = agent.player.bank.limits[:,:5]
    assert len(data['games'])==16
    for i,g in enumerate(data['games']):
        agent.begin((-1,1)[i%2])
        for k,p in enumerate(g['points']):
            card,shot = feed.required_serve(deck[i//8],i%8,k)
            assert p['card']==card and p['shot']==shot
            agent.point()
            ref = np.asarray(ready[:5])
            paid = {e['step'] for e in p['events'] if e['kind']=='legal_return' and e['side']==1}
            for j,((receipt,x,q,r),u) in enumerate(zip(p['obs'],p['actions'],strict=True)):
                assert receipt==(j in paid)
                np.testing.assert_array_equal(ref,r)
                cmd = agent.step(receipt,x,np.array(q),ref)
                assert np.max(abs(cmd))<=.8
                np.testing.assert_array_equal(u,np.r_[cmd,0.])
                ref = np.clip(ref+stride*cmd,lo,hi)
        assert g['requests']==agent.requests and g['history']==agent.player.memory.count


def run(slot):
    from scripts.experimental import tt462_streak_witness as feed
    def save(path,d):
        for f in (__file__,feed.__file__):
            d['pins'][str(Path(f).resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,d)
    from scripts.experimental import tt1188_switch_witness as w
    original = w.replay
    games = _read(ROOT/ROLES[slot]/f'live-{slot}.json.gz')['games']
    records = iter((i,p) for i,g in enumerate(games) for p in g['points'])
    def replay(a,point,opening):
        i,p = next(records)
        assert point==p
        trace = []
        with job.material(a,job.LEVELS[i],trace):
            proof = original(a,point,opening)
        assert trace==p['damping']
        return proof
    def reissue(arm,d,deck,ready):
        check(arm,d,[job.deck_for(i,set()) for i in (0,1)],ready)
    def path(panel):
        return ROOT.parent/job.ROSTERS[panel]/'allocation.json'
    with (patch.multiple(witness,ROOT=ROOT/ROLES[slot],reissue=reissue,_write=save),
          patch.object(game,'source',path),patch.object(w,'replay',replay)):
        witness.run(slot)
    assert next(records,None) is None


if __name__=='__main__':
    run(int(sys.argv[1]))
