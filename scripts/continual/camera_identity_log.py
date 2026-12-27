"""Review clock sensitivity in one saved, local Ready v3 record. No device interface."""
import argparse
import json
from pathlib import Path

from . import camera_identity as check, ready_phase_audit as reader


def observed(o, r):
    if not (o.ball and o.face and o.point and o.processed and r):
        return None
    wrist = (o.wt, o.wrist[1], o.wrist[2], o.repeated) if o.wrist else ()
    return check.Frame(o.stamp, o.read, (o.ball[0]-o.face[0])/r, (o.face[1]-o.ball[1])/r, *wrist)


def wrist_details(marks):
    details = []
    names = ('Approach 1', 'Approach 2', 'Return 1', 'Return 2')
    for name, f in zip(names, marks, strict=True):
        if f.wt is None:
            details.append(dict(mark=name, problem='missing wrist'))
            continue
        age = f.read - f.wt
        skew = f.wt - f.t
        issue = ('reused wrist' if f.repeated else
                 'wrist over 65 ms old' if age > .065 else
                 'stamp mismatch of at least 35 ms' if abs(skew) >= .035 else
                 'unexpected wrist radius' if not 9 < f.radius < 55 else None)
        details.append(dict(mark=name, problem=issue, age_ms=reader.ms(age), skew_ms=reader.ms(skew)))
    return details


def inspect(data):
    """Only numeric discrepancies and fixed messages leave the reader."""
    result = reader.review(data)
    frames, _ = reader.parse(data)
    events = []
    for e in result['events']:
        item = dict(large=e['count'], read_ms=e['large'][0]['read_ms'],
                    prior_rise=e['supported'], issues=e['reasons'])
        events.append(item)
        j = e['index']+e['count']
        if j < 2 or j+2 > len(frames):
            item['missing'] = 'Incomplete four-mark window'
            continue
        marks = [observed(f, frames[j+1].radius) for f in frames[j-2:j+2]]
        if not all(marks):
            item['missing'] = 'Missing side evidence'
            continue
        try:
            residual = check.measure(marks)
        except ValueError:
            item['missing'] = 'Discontinuous camera record'
            continue
        item.update(confirm_ms=e['following']['read_ms'], wrist=wrist_details(marks),
                    side_x=residual['horizontal'],
                    side_vertical=residual['side'], wrist_vertical=residual['learned'],
                    intersection=check.meeting(marks),
                    timing=check.clock_margin(marks) if e['supported'] else None)
    return dict(notice=reader.NOTICE, example=result['example'], events=events,
                units='Side discrepancies in held radii. Clock margin in ms is a model sensitivity only.')


def read(path):
    try:
        reader.need(not path.is_symlink() and path.is_file() and path.stat().st_size <= 32*1024*1024,
                    'Unsupported file')
        return inspect(json.loads(path.read_bytes()))
    except reader.Unsupported as exc:
        return dict(skipped=str(exc))
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError, ArithmeticError):
        return dict(skipped='Unreadable or incomplete record')


def lines(report):
    if 'skipped' in report:
        yield 'Skipped. ' + report['skipped']
        return
    yield report['notice']
    yield report['units']
    if report['example']:
        yield 'Synthetic example'
    if not report['events']:
        yield 'No early size interruption found with a known scale.'
    for event in report['events']:
        noun = 'mark' if event['large'] == 1 else 'marks'
        yield f"At {event['read_ms']:g} ms, {event['large']} enlarged {noun}."
        if 'missing' in event:
            yield event['missing']
            continue
        if event['prior_rise']:
            yield f"Earlier rise flag at {event['confirm_ms']:g} ms."
        else:
            yield 'Earlier rise check inconclusive. ' + ', '.join(event['issues'])
        for f in event['wrist']:
            if f['problem']:
                yield f"{f['mark']} has {f['problem']}."
        for k, label in (('side_x', 'Side horizontal'), ('side_vertical', 'Side vertical'),
                         ('wrist_vertical', 'Gripper versus side vertical')):
            yield label + (' unavailable.' if event[k] is None else f" {round(event[k], 3) or 0.:+.3f} radii.")
        m = event['timing']
        if m:
            yield (f"A relative shift of {m['margin_ms']:.2f} ms in one direction could "
                   "overturn this flag. Actual exposure delay is unknown.")
        else:
            yield 'No timing margin. Evidence missing or outside the comparison window.'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('--text', action='store_true', help='Show a short summary instead of numeric JSON')
    args = parser.parse_args()
    report = read(args.path)
    print('\n'.join(lines(report)) if args.text else json.dumps(report, indent=2, allow_nan=False))
    if 'skipped' in report:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
