"""CL562. Isolated process only. File-only timing rehearsal with a surveyed roll."""
from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
import json
from unittest.mock import patch
import numpy as np
from . import consumed_guard as guard, body_retest as drop
from .consumed_guard import queue,shadow,compact_guard


def motor(data,angle,role):
    if type(angle) not in (float,int) or not np.isfinite(angle) or abs(angle)>2:
        raise ValueError('Expected a surveyed roll within two degrees')
    if role not in ('online','frozen'):
        raise ValueError(role)
    q = queue.start.quantized(data)['encoders'][0]['q']
    step = drop.transform(dict(q=q,visible=[angle]),role,drop.study.build,None,None)
    bus = step.__self__
    p = bus.player
    p.model = compact_guard.compact.Compact.from_prior(p.model)
    # CL551 stamps exposures from the recording, replacing fixed simulation lag.
    if not isinstance(p.flight,drop.source.reflex.prior.job.Exposure):
        raise ValueError('Unknown flight estimator')
    p.flight = p.flight.flight
    return bus


@contextmanager
def selected(angle,role):
    def check(data,pending,bus_ns,**kwargs):
        instance = motor(data,angle,role)
        def install():
            return patch.object(shadow.snapshot,'restore',return_value=instance)
        with patch.object(compact_guard,'install',install):
            return original(data,pending,bus_ns,**kwargs)
    original = guard.check
    with patch.object(guard,'check',check):
        yield


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--bus-ns',type=int,required=True)
    cli.add_argument('--roll-deg',type=float,required=True)
    cli.add_argument('--role',choices=('online','frozen'),required=True)
    args = cli.parse_args()
    rows,data = [json.loads((args.folder/f'{n}.json').read_text()) for n in ('frames','control')]
    with selected(args.roll_deg,args.role):
        print(json.dumps(guard.replay(args.folder,rows,data,args.bus_ns),allow_nan=False))
