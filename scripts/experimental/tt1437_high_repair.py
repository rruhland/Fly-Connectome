"""Keep the new block state independent of TT823 and TT919 skill attributes."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt1436_high_games as G
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1437_high_repair')


class Center(G.H.T.Select):
    raised_at = None

    def step(self,j,x,q,prev,ref,limits):
        if self.raised_at is None:
            u = super().step(j,x,q,prev,ref,limits)
            if not G.K.cue(x):
                return u
            self.raised_at = j
            goal = G.K.goal(self.arm,x)
            self.center_commands = G.K.block(goal,ref,limits,1)
        self.choice = dict(high_block=self.raised_at,clock=None,slow=False)
        return self.center_commands[j-self.raised_at]


def design():
    ROOT.mkdir(exist_ok=True)
    for label in G.PANELS:
        folder = ROOT/label
        folder.mkdir()
        src = G.ROOT/label/'protocol.json'
        p = _read(src)
        for f in (Path(__file__),src,src.parent/'fixed-00.json.gz'):
            p['pins'][str(f.resolve().relative_to(Path.cwd()))] = _hash(f)
        p['repair'] = ('TT1436 stopped on slot one of both panels. Shared start and high '
                       'fields collided with inherited attributes. Use unique fields. '
                       'Restart both at slot zero. Keep all methods and criteria.')
        _write(folder/'protocol.json',p)


if __name__=='__main__':
    if sys.argv[1]=='design':
        design()
    else:
        with patch.multiple(G,High=Center,ROOT=ROOT):
            getattr(G,sys.argv[1])(*sys.argv[2:])
