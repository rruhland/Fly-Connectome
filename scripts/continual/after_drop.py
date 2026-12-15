"""CL169. Carry the unmodified scalar memory out of each CL167 drop."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import single_drop as source
from .single_table import live,deck,digest,_read
from .single_drop import TOOLS,ROLES

ROOT = Path('artifacts/cl169_after_drop')
PLAN = ROOT/'PROTOCOL.md'
RESERVE = ROOT.parent/'tt2415_cl169_roster'


def context():
    return patch.multiple(deck,ROOT=ROOT,PLAN=PLAN,RESERVE=RESERVE,DECK=RESERVE/'allocation.json',
                          SOURCE=ROOT/'sources.json.gz',SEED=31669000)


def setup():
    return patch.multiple(live,ROOT=ROOT,PLAN=PLAN,deck=deck,ANGLES=TOOLS,ROLES=ROLES)


def memory(slot,role):
    meta = _read(source.ROOT/f'run-{slot}.json')
    for i in range(4):
        f = source.ROOT/f'{slot*4+i}-{role}.json.gz'
        assert digest(f)==meta['pins'][str(f)]
        d = _read(f)
        assert d['method']==role and d['role']=='frozen' and d['final']['trials']==0
        yield d['amount']


def protocol(i,name):
    p = live.protocol(i,name)
    for f in (Path(__file__),source.ROOT/f'run-{i}.json',source.ROOT/'results.json'):
        p['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
    p['gate'] = 'CL169 reuse only.'
    return p


def run(slot,role):
    assert _read(source.ROOT/'results.json')['advance']
    original = live.protocol
    values = memory(slot,role)
    class Carry(live.Calibration):
        def __init__(self,arm,shift,name):
            super().__init__(arm,shift,'zero')

        def start(self):
            self.amount = next(values)

    def build(i,name):
        with patch.object(live,'protocol',original):
            return protocol(i,name)
    with context(),setup(),patch.multiple(live,protocol=build,Calibration=Carry):
        live.run(slot,role)
    assert next(values,None) is None


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    if len(sys.argv)==1:
        with context():
            deck.design()
    else:
        run(int(sys.argv[1]),sys.argv[2])
