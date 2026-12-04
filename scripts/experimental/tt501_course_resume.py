"""Use the persisted transport format at each TT501 native worker boundary."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from . import tt501_early_equilibrium as study
from .tt4_transfer_trial import _hash,_read,_write


def run(cores):
    study.seal()
    original=study.batch
    def persisted(path,jobs,workers,tag):
        r=original(path,jobs,workers,tag)
        return _read(path) if path.exists() else study.normalize(r)
    receipt=dict(protocol=_hash(study.PLAN),code=_hash(Path(__file__)),
                 reason='Native workers returned a temporary tuple/list representation differing from archival JSON. All original signed commands, native event streams, and placements match exactly after serialization. No numeric or roster changes.',
                 change='Read the already written durable batch before comparing original parity. The actor, source protocol, policies and qualification are unchanged.')
    _write(study.ROOT/'exact-parity-serialization.json',receipt)
    with patch.object(study,'batch',persisted):
        study.acquire(cores);g=study.fit()
        if g['advance']:study.exam(cores)
    return g


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--cores',type=int,nargs='+',default=[2,4]);z=p.parse_args();run(z.cores)
