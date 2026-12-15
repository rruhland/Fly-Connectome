"""CL257. Reissue the frozen CL242 sessions and save all 85 earned inputs."""
from pathlib import Path
from unittest.mock import patch
from . import low_capture as cap,recall_games as live
from .low_capture import _read,_write,digest

ROOT = Path('artifacts/cl257_midflight')


def games(files):
    for i in range(2):
        folder = live.ROOT/f'panel-{i}'
        meta = folder/'results.json'
        files.add(meta)
        data = _read(meta)
        paths = sorted(folder.glob('case-*/frozen/direct/fixed-*.json.gz'))
        assert len(paths)==16
        for f in paths:
            files.add(f)
            assert data['pins'][str(f)]==digest(f)
            yield i,f,_read(f)


def run(slot,core):
    with patch.multiple(cap,ROOT=ROOT,games=games):
        cap.run(slot,core)
    path = ROOT/f'cuts-{slot}.json'
    d = _read(path)
    for x in (Path(__file__),Path(live.__file__)):
        d['pins'][str(x.resolve().relative_to(Path.cwd()))] = digest(x)
    _write(path,d)


if __name__=='__main__':
    with patch.object(cap.cap,'ROOT',ROOT):
        cap.cap.batch(run,'cuts')
