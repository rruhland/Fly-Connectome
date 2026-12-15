"""CL258. Reconstruct the 29 earned cues in the original CL255 games."""
from pathlib import Path
from unittest.mock import patch
from . import low_capture as cap,serve_games as games,midflight_trials as old
from .low_capture import _read,_write,digest

ROOT = Path('artifacts/cl258_timing')


def entries(files):
    meta = games.ROOT/'results.json'
    files.add(meta)
    data = _read(meta)
    seen = set()
    for i in range(2):
        path = old.ROOT/f'panel-{i}.json'
        files.add(path)
        seen.update(r['launch'] for r in _read(path)['rows'])
    test = {r['launch'] for r in data['checks']['stock']['records']}
    assert len(test)==12 and len(seen)==28 and test.isdisjoint(seen)
    paths = sorted(games.Deck.root.glob('case-*/stock/direct/fixed-*.json.gz'))
    assert len(paths)==16
    for f in paths:
        files.add(f)
        assert data['pins'][str(f)]==digest(f)
        yield 0,f,_read(f)


def run(slot,core):
    with patch.multiple(cap,ROOT=ROOT,games=entries):
        cap.run(slot,core)
    path = ROOT/f'cuts-{slot}.json'
    d = _read(path)
    for x in (Path(__file__),Path(games.__file__)):
        d['pins'][str(x.resolve().relative_to(Path.cwd()))] = digest(x)
    _write(path,d)


if __name__=='__main__':
    with patch.object(cap.cap,'ROOT',ROOT):
        cap.cap.batch(run,'cuts')
