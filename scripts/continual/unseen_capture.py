"""CL156. Reconstitute all earned, stock CL152 trajectories."""
from pathlib import Path
from unittest.mock import patch
from . import arc_deck, upright_capture as source
from .upright_capture import cap,LEAD,_read,digest

ROOT = Path('artifacts/cl156_unseen_choices')
PLAN = ROOT/'PROTOCOL.md'


def points(files):
    files.update([Path(cap.__file__),Path(source.__file__),Path(arc_deck.__file__)])
    i = 0
    for g,n in enumerate((23,29)):
        deck = arc_deck.Deck(g)
        path = deck.root/'results.json'
        files.add(path)
        pins = _read(path)['pins']
        assert all(digest(k)==v for k,v in pins.items())
        start = i
        for game in sorted(deck.root.glob('case-*/stock/direct/fixed-*.json.gz')):
            files.add(game)
            assert digest(game)==pins[str(game)]
            for p in _read(game)['points']:
                for k,w in enumerate(p['windows'][1:],1):
                    assert len(w['pre'])==LEAD and p['credit'][k-1]['legal']
                    yield i,k,p
                    i += 1
        assert i-start==n


def run(slot,core):
    with patch.multiple(cap,PLAN=PLAN,LEAD=LEAD,points=points,__file__=__file__):
        cap.run(slot,core)


def batch(fn,stem):
    with patch.object(cap,'ROOT',ROOT):
        cap.batch(fn,stem)


if __name__=='__main__':
    batch(run,'cuts')
