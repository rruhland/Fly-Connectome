"""CL398. Hold all opening movements constant during anticipatory learning."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import early_intent as learn
from .early_intent import ROOT,ROLES,game,replay,digest,_read,_write


@contextmanager
def context():
    gate = ROOT/'screen.json'
    result = _read(gate)
    assert result['passed'] and all(digest(k)==v for k,v in result['pins'].items())
    def save(path,d):
        for mod in (game,learn,learn.fast,learn.fast.live,learn.fast.ensemble,learn.fast.ensemble.job,
                    learn.fast.ensemble.forecast,game.source,replay):
            f = Path(mod.__file__)
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        for f in (Path(__file__),gate):
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,d)
    with (patch.multiple(game,ROOT=ROOT,ROLES=ROLES,player=learn.Rally,_write=save),
          patch.multiple(replay,ROOT=ROOT,ROLES=ROLES,_write=save)):
        yield


if __name__=='__main__':
    s = int(sys.argv[1])
    with context():
        (game.run if s<4 else replay.run)(s%4)
