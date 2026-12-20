"""CL693. Transfer moments only through the observation space used in the new task."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import second_encounter as prior,fresh_motion as test
from .second_encounter import old,exchange,audit,proof,worker,digest,SOURCE,ARCHIVE
from .fresh_motion import live

ROOT = Path('artifacts/cl693_conditional_return')
STATE = ROOT/'state.json.gz'
ROLES = ('baseline','raw','conditional','minimum')
N = 8
Base = live.Rally


def complete(g,b,after,target,minimum):
    p = np.stack([exchange.body.projection(h+1) for h in range(len(g))])
    tr = p.transpose(0,2,1)
    cross = tr if minimum else g@tr
    lift = np.linalg.solve(p@cross,cross.transpose(0,2,1)).transpose(0,2,1)
    np.testing.assert_allclose(p@lift,np.broadcast_to(np.eye(6),p.shape[:2]+(6,)),atol=1.e-11)
    use = lift@p
    new_g = g+use@(after-g)@use.transpose(0,2,1)
    new_b = b+(use@(target-b)[...,None])[...,0]
    np.testing.assert_allclose(p@new_g@tr,p@after@tr,rtol=1.e-11,atol=1.e-10)
    np.testing.assert_allclose(p@new_b[...,None],p@target[...,None],rtol=1.e-11,atol=1.e-10)
    return new_g,new_b


def acquire():
    files = {Path(__file__),ROOT/'PROTOCOL.md',ARCHIVE/'results.json',Path(prior.__file__),
             Path(proof.__file__),Path(proof.proof.__file__),Path(exchange.body.__file__),test.ALLOCATION}
    # Run only the first donor through the two-slot historical reader.
    with patch.object(old.repeat,'CONTROL',old.warm.CONTROL):
        banks,_ = old.checkpoints(files)
    assert old.repeat.CONTROL not in files
    train = worker._read(old.warm.CONTROL)['games'][:8]
    ids = {p['card']['id'] for g in train for p in g['points']}
    deck = worker._read(test.ALLOCATION)['deck']
    assert ids.isdisjoint(map(int,deck['fingerprints']))
    table = banks[SOURCE]
    with patch.object(audit,'ROOT',ARCHIVE),patch.object(audit.job,'build',prior.build),patch.object(
            audit.check,'inspect',proof.inspect):
        joint,v,_ = audit.replay(0,SOURCE,table,files)
    assert v['flights']==4
    _,g,b = table.prior
    raw = joint.gram,joint.rhs
    state = dict(baseline=(g,b),raw=raw,conditional=complete(g,b,*raw,False),minimum=complete(g,b,*raw,True))
    return dict(roles={k:[x.tolist() for x in pair] for k,pair in state.items()},
                labels=joint.n,ids=sorted(ids),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


class Rally(Base):
    def __init__(self,role,train,files):
        super().__init__('carry',train,files)
        files.update((Path(__file__),STATE,Path(test.__file__)))
        data = worker._read(STATE)
        assert all(digest(p)==v for p,v in data['pins'].items())
        g,b = map(np.array,data['roles'][role])
        self.player.model.prior = live.solve(g,b),g,b


def run(slot):
    if slot<0:
        t = process_time()
        data = acquire()
        worker._write(STATE,dict(data,cpu=process_time()-t))
        return
    with patch.object(live.panel,'ALLOCATION',test.ALLOCATION),patch.multiple(
            live,ROOT=ROOT,ROLES=ROLES,Rally=Rally,N=N),live.context():
        (live.game.run if slot<4 else live.replay.run)(slot%4)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
