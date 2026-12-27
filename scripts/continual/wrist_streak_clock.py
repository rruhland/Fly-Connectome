"""Review host timing during missing side detections in existing numeric Ready v3 drops."""
import argparse
from collections import Counter
from itertools import groupby
import json
from pathlib import Path

if __package__:
    from . import ready_optical_check as reader
else:
    import ready_optical_check as reader

NOTICE = ('Host stamps only. Unknown exposure ages can reverse their order. '
          'This cannot identify the ball, verify a release or authorize motion.')


def timing(record):
    """Use the latest visible side mark before the current host batch."""
    frames, _ = reader.parse(record)
    watches = record.get('onset', {}).get('wrist', [None]*len(frames))
    active = reader.number(record['active'])
    known = {}
    gaps = []
    last_side = None
    for _, indices in groupby(range(len(frames)), key=lambda j: frames[j].read):
        batch = list(indices)
        for j in batch:
            f = frames[j]
            clock = watches[j]
            mark = record['marks'][j][2]
            lead = lag = None
            if mark is None:
                state = 'missing wrist mark'
            elif clock is None:
                state = 'missing wrist clock'
            else:
                wt = clock[0]-active
                if wt in known:
                    reader.require(known[wt][1] == mark, 'Inconsistent duplicate wrist mark')
                    state = 'same read' if known[wt][0] == f.read else 'reused wrist mark'
                elif known and wt < max(known):
                    state = 'out of order'
                elif last_side is None:
                    state = 'no earlier side mark'
                else:
                    state = 'distinct'
                    lead = 1000*(wt-last_side)
                    lag = 1000*(f.read-wt)
                known.setdefault(wt, (f.read, mark))
            if f.read >= 0 and f.ball is None:
                gaps.append(dict(index=j, read_ms=1000*f.read, state=state, wrist_age_ms=lag,
                                 lead_ms=lead, minus16_ms=None if lead is None else lead-16.,
                                 minus32_ms=None if lead is None else lead-32.))
        for j in batch:
            if frames[j].ball is not None:
                last_side = frames[j].t
    return dict(samples=len(frames), gaps=gaps, counts=dict(Counter(g['state'] for g in gaps)))


def read(path):
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 32*1024*1024:
            raise ValueError('Unsupported input')
        return timing(json.loads(path.read_bytes()))
    except (OSError, ValueError, TypeError, OverflowError, KeyError, IndexError, RecursionError,
            AttributeError):
        return dict(skipped=True)


def lines(report):
    if report.get('skipped'):
        return ['Skipped unreadable or unsupported file']
    gaps = report['gaps']
    output = [f"{len(gaps)} missing side marks at or after activation"]
    for gap in gaps:
        line = f"  Read +{gap['read_ms']:.1f} ms  "
        if gap['lead_ms'] is None:
            line += gap['state']
        else:
            line += (f"wrist stamp lead {gap['lead_ms']:+.1f} ms  "
                     f"with 16 ms extra age {gap['minus16_ms']:+.1f} ms  "
                     f"with 32 ms extra age {gap['minus32_ms']:+.1f} ms")
        output.append(line)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path, help='One saved JSON file or folder')
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    p = args.path
    paths = []
    try:
        if not p.is_symlink():
            paths = sorted(p.glob('*.json')) if p.is_dir() else [p]
    except OSError:
        pass
    result = [read(f) for f in paths]
    if args.json:
        print(json.dumps(dict(notice=NOTICE, reports=result), allow_nan=False))
    else:
        print(NOTICE)
        if not result:
            print('No supported input selected')
        for i, report in enumerate(result, 1):
            print(f'File {i}', *lines(report), sep='\n')
    return int(not result or any(r.get('skipped') for r in result))


if __name__ == '__main__':
    raise SystemExit(main())
