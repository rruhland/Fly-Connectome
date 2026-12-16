"""CL328. Reconstruct the policy from public observations and separately rerun physics."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import active_switch_trials as trial,unassisted_replay as witness
from .active_switch_trials import ROOT,game,job,_read,_write,digest


def check(arm,data,panel,deck,ready):
    expected,player = trial.prepare(arm,set(),panel,data['online'])
    assert deck==expected
    from scripts.experimental import tt462_streak_witness as feed
    assert data['feeds_sha256']==digest(feed.motor.G.FEEDS)
    stride,lo,hi = player.player.limits[:,:5]
    for i,(g,card) in enumerate(zip(data['games'],deck['assessment'],strict=True)):
        transform = job.interface(trial.setting(panel,i))
        player.begin((-1,1)[i%2])
        for k,p in enumerate(g['points']):
            card,shot = feed.required_serve(deck,i,k)
            assert p['card']==card and p['shot']==shot
            player.point()
            ref = np.asarray(ready[:5])
            paid = {e['step'] for e in p['events'] if e['kind']=='legal_return' and e['side']==1}
            for j,((receipt,x,q,r),sent,u) in enumerate(zip(p['obs'],p['issued'],p['actions'],strict=True)):
                assert receipt==(j in paid)
                np.testing.assert_array_equal(ref,r)
                command = player.step(receipt,x,q)
                np.testing.assert_array_equal(command,sent)
                assert np.max(abs(command))<=.8
                delivered = np.clip(transform@command,-.8,.8)
                np.testing.assert_array_equal(u,np.r_[delivered,0.])
                ref = np.clip(ref+stride*delivered,lo,hi)
        assert g['requests']==player.requests and g['history']==player.estimate.n


def run(slot):
    def reissue(arm,data,deck,ready):
        check(arm,data,slot%2,deck,ready)

    def save(path,d):
        d['pins'][str(Path(__file__).resolve().relative_to(Path.cwd()))] = digest(__file__)
        _write(path,d)

    with patch.multiple(witness,ROOT=ROOT,reissue=reissue,_write=save),patch.object(game,'source',trial.source):
        witness.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
