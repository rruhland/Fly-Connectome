"""Separate TT1437's native reissue from its already initialized physical driver."""
from types import SimpleNamespace
from unittest.mock import patch
import sys
from . import tt1437_high_repair as H
from . import tt1185_switch_audit as M
from .tt4_transfer_trial import _hash,_read,_write

G,W = H.G,H.G.W


def replay(label):
    folder = H.ROOT/label
    role = SimpleNamespace(ROOT=folder,PLAN=folder/'protocol.json')
    with (patch.object(G.H.H,'S',G.PANELS[label].S),
          patch.multiple(W,ROOT=folder/'replay',ROLES={'fixed':role})):
        W.witness('fixed')


def audit():
    with patch.object(G,'ROOT',H.ROOT):
        G.report()
    result = {}
    for label in G.PANELS:
        root = H.ROOT/label
        report = _read(root/'fixed.json')
        games = []
        for i,h in enumerate(report['files']):
            f = root/f'fixed-{i:02}.json.gz'
            assert _hash(f)==h
            games.append(_read(f))
        result[label] = M.summarize(M.records(games))
    _write(H.ROOT/'changes.json',dict(summary=_hash(H.ROOT/'summary.json'),
        checker=_hash(G.Path(__file__)),results=result))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
