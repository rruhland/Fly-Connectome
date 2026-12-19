"""CL607. File-only timing and stereo contribution before first motion."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch
from . import side_rehearsal as motor, static_scene as content
from .mount_guard import guard,selected

ROOT = Path('artifacts/cl607_first_stereo')


def screen(views,first):
    early = [views[t] for t in sorted(views) if first is not None and t<=first]
    enough = len(early)>=3 and early[-3:]==['both']*3
    return dict(first=first,packets=len(early),modes=dict(Counter(early)),early_stereo=enough)


def evaluate(rows,samples,data,role,bus_ns,roll_deg,*,costs=None,cost=None):
    start,ticks,_ = guard.shadow.validate(data)
    modes = {}
    geometry = guard.queue.geometry
    def record(cameras,outer,wrist,row,previous):
        mono,pair,current = geometry(cameras,outer,wrist,row,previous)
        if pair is not None:
            reason = 'both'
        elif mono is None:
            reason = 'missing_outside'
        elif previous is None or current is None:
            reason = 'missing_wrist'
        else:
            reason = 'unpaired'
        modes[row['outside_ns']] = reason
        return mono,pair,current
    with patch.object(guard.queue,'geometry',record):
        pending,report = guard.original.delivery(rows,samples,start,ticks,costs=costs)
    with patch.object(motor.mount,'motor',motor.motor),selected(roll_deg,role):
        timing = guard.check(data,pending,bus_ns,cost=cost)
    early = screen({t:modes[packet[1]] for t,packet in pending.items()},timing['first'])
    blocked = timing['reason'] or (None if early['early_stereo'] else 'insufficient_early_stereo')
    return dict(early=early,timing=timing,delivery=report,blocked=blocked)


def check(folder,role,bus_ns,roll_deg):
    rows = json.loads((folder/'frames.json').read_text())
    summary = content.screen(content.stamps(folder,rows))
    if summary['first_pair'] is not None:
        return dict(content=summary,blocked='duplicate_image')
    data = json.loads((folder/'control.json').read_text())
    samples = guard.queue.extract(folder,rows)
    return dict(content=summary,**evaluate(rows,samples,data,role,bus_ns,roll_deg))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--role',choices=('online','frozen'),required=True)
    cli.add_argument('--bus-ns',type=int,required=True)
    cli.add_argument('--roll-deg',type=float,required=True)
    result = check(**vars(cli.parse_args()))
    print(json.dumps(result,allow_nan=False))
    if result['blocked'] is not None:
        raise SystemExit(1)
