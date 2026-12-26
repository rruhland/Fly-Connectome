"""Offline physical reachability from identical authorized actions through first flight."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import sliding_impact as fork, spin_ambiguity as spin, support_prefix as support
from . import handle_reach as cue

ROOT = Path('artifacts/cl1495_common_opening')


def capture(g, reverse=False):
    from . import spin_pair as trial, release_runway as start
    job = trial if reverse else trial.original
    path = job.path(g,'table')
    angles = tuple((-x,-x) for x in trial.table.ANGLES)
    launch = trial.launch if reverse else trial.LAUNCH
    with (patch.multiple(job.base.original,ANGLES=angles,launch=launch),
          job.base.condition('cl1434','vision') as run,TemporaryDirectory() as directory):
        adapter = SimpleNamespace(**vars(run))
        adapter.ROOT = Path(directory)
        offers = list(run.offers(g))[:2]
        adapter.panel = SimpleNamespace(spin=run.spin,offers=lambda _:offers,prior=run.previous.prior)
        adapter.path = lambda _:path
        # fast_impact.design does not read the scores. It requires one place per row.
        records = [None]*8*g+[None,None]
        (adapter.ROOT/'results.json').write_text(json.dumps(dict(groups=dict(online=records))))
        with patch.object(start,'run',adapter):
            rows,_ = start.capture(g)
    assert len(rows)==2
    return rows


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def prepare():
    from . import spin_pair as trial
    rows = []
    with fork.runtime() as test:
        for g in range(4):
            for m in (False,True):
                out = capture(g,m)
                print(g,m,fork.verify(test,out),flush=True)
                if m:
                    assert np.array_equal(left[0]['params'],np.array(out[0]['params'])*np.r_[np.ones(138),-1,1,1,1])
                else:
                    left = out
                    rows.extend(out)
    return rows


def save_prefix():
    rows = prepare()
    with (ROOT/'prefix.json').open('x') as f:
        json.dump(dict(rows=rows,cpu=support.cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    save_prefix()
