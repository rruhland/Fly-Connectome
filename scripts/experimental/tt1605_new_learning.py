"""New TT1366 panel testing the causal effect of public value updates."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt1603_live_credit as G
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1605_new_learning')
MODES = ('online','frozen','prior','cold')
A = G.L.F.A


def design():
    ROOT.mkdir()
    with patch.multiple(A,ROOT=ROOT,SEED=16051212,N=12):
        deck,n,sources = A.allocate()
    _write(ROOT/'sources.json.gz',sources)
    src = G.ROOT/'online/protocol.json'
    old = _read(src)
    for f in (G.F.PLAN,G.L.PLAN,G.F.N.PLAN):
        previous = _read(f)['deck']['fingerprints']
        for k in ('keys','values'):
            assert set(getattr(deck['fingerprints'],k)()).isdisjoint(getattr(previous,k)())
    assert set(map(int,deck['fingerprints'])).isdisjoint(r['launch'] for r in
        _read(G.U.ROOT/'summary.json')['rows'])
    assert set(map(int,deck['fingerprints'])).isdisjoint(_read(G.U.PLAN)['sources'])
    files = [Path(__file__),Path(G.__file__),Path(A.__file__),ROOT/'sources.json.gz',src]
    for mode in G.MODES:
        files.extend(G.ROOT/mode/f'fixed-{i:02}.json.gz' for i in range(3))
    old['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    assert all(_hash(Path(f))==h for f,h in old['pins'].items())
    for mode in MODES:
        folder = ROOT/mode
        folder.mkdir()
        p = dict(old,mode=mode,deck=deck,allocator_files=n,
          method='Twelve preassigned fresh TT1366 starts per condition. Historical '
          'TT1602 gate missed, but first three TT1603 games differed with live '
          'credit. Test whether online advantage replicates on other launches. '
          'Same TT994 memory and direct TT1603 interface across roles. Prior always '
          'uses original stroke. Frozen uses 97 paired earlier experiences. Online '
          'also learns from selected public outcomes across starts. Cold starts '
          'without paired examples but shares movement options, TT994 skills and '
          'online update. All base memories continue learning except on displaced '
          'strokes. No changed actions on a point opening. No between-arm updates. '
          'All native games and reissue, actual switch and partner results. '
          'Development only. Do not alter the rule after enrollment.',
          gate='Seek two net matched saves over prior, more total than prior, frozen '
          'and cold, no median or zero regression vs prior, at least 99% physical '
          'replies and a first matched gain over frozen. No promotion otherwise.')
        _write(folder/'protocol.json',p)
    print(_hash(ROOT/'online/protocol.json'),n,flush=True)


def play(mode,slot):
    assert mode in MODES
    with patch.multiple(G,ROOT=ROOT,MODES=MODES):
        G.run(mode,slot)


def witness(mode):
    with patch.multiple(G,ROOT=ROOT,MODES=MODES):
        G.witness(mode)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
