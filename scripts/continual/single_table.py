"""CL167. One independent observation per freshly mounted racket."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import live_impulse as live, switch_deck as deck, live_impulse_score as audit
from . import impact_readout as reader, impulse_roll
from .impact_readout import digest,_read,_write

ROOT = Path('artifacts/cl167_one_shot')
PLAN = ROOT/'PROTOCOL.md'
RESERVE = ROOT.parent/'tt2414_cl167_roster'
TOOLS = (.05,-.05,.20,-.20)


def context():
    return patch.multiple(deck,ROOT=ROOT,PLAN=PLAN,RESERVE=RESERVE,DECK=RESERVE/'allocation.json',
                          SOURCE=ROOT/'sources.json.gz',SEED=31667000)


def setup():
    return patch.multiple(live,ROOT=ROOT,PLAN=PLAN,deck=deck,ANGLES=TOOLS)


def protocol(i,name):
    p = live.protocol(i,name)
    f = Path(__file__).resolve().relative_to(Path.cwd())
    p['pins'][str(f)] = digest(f)
    p['gate'] = 'CL167 one observed stroke per new mount.'
    return p


def run(slot):
    original = live.protocol
    def build(i,name):
        with patch.object(live,'protocol',original):
            return protocol(i,name)
    with context(),setup(),patch.object(live,'protocol',build):
        live.run(slot,'zero')


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    if len(sys.argv)==1:
        with context():
            deck.design()
    else:
        run(int(sys.argv[1]))
