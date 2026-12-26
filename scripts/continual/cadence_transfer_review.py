"""Offline review of vertical side face centers in existing Ready v3 records."""
import argparse
import json
from math import isfinite
from pathlib import Path

from .cadence_transfer import Clock, Frame, intervals


NOTICE = ("Relative timing evidence only. 'locked' means travel follows the recorded "
          "long interval. 'uniform' means travel follows equal spacing. A null "
          "preference is unresolved. Neither result establishes exposure age, "
          "safety or permission for movement.")


def number(value):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError('Expected a finite number')
    return float(value)


def frames(data):
    if data.get('version') != 3 or data.get('summary',{}).get('demo'):
        raise ValueError('Expected a non-demo numeric Ready v3 record')
    completed = {number(e['sampled']) for e in data['exchanges']}
    previous = None
    for sample, marks in zip(data['samples'],data['marks'],strict=True):
        stamp = number(sample['stamp'])
        now = number(sample['sampled'])
        if stamp>now or previous and (stamp<=previous.stamp or now<previous.read):
            raise ValueError('Invalid frame order')
        face = marks[0] if now in completed else None
        y = None if face is None else number(face[1])
        if y is not None and not 0<=y<480:
            raise ValueError('Invalid vertical face coordinate')
        # Never bridge an aborted exchange by discarding its frame position.
        previous = Frame(stamp,now,y)
        yield previous


def review(data):
    onset = None if data['active'] is None else number(data['active'])
    path = list(frames(data))
    available = list(intervals(path))
    reports = {}
    for method in ('cubic','simple'):
        clock = Clock()
        times = []
        for w in available:
            vote = w[method]['vote']
            if vote is None:
                continue
            clock.observe(w,method)
            ms = round((w['received']-onset)*1000,3) if onset is not None else None
            times.append(dict(received_ms_from_activation=ms,vote=vote))
        reports[method] = dict(votes=times,preference=clock.choice)
    return dict(activated=onset is not None, frames=len(path), unavailable=sum(f.y is None for f in path),
                complete_windows=len(available), moving=sum(w['moving'] for w in available), **reports)


def main():
    parser = argparse.ArgumentParser(description=NOTICE)
    parser.add_argument('records',nargs='+',type=Path,help='Existing numeric Ready v3 JSON files')
    args = parser.parse_args()
    print(json.dumps(dict(notice=NOTICE,records=[review(json.loads(p.read_bytes())) for p in args.records]),
                     allow_nan=False,indent=2))


if __name__=='__main__':
    main()
