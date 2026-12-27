"""CL1778. Time the missed assessments against stopped public histories, post hoc."""
import argparse
import gzip
import json
from pathlib import Path

from . import drop_response_check_kit as kit, drop_response_check_score as study

ROOT = study.ROOT


def row_timing(row, entry):
    if entry['id'] != row['seed'] or study.grade(row) != entry['actual']:
        raise ValueError('Different simulation')
    if not entry['actual']:
        return None
    t = row['contacts'][1]['time']
    d = row['detections'][-1]['gate']
    stop = next((x['obs']['now'] for x in row['trace'] if x['stopped']), None)
    view = entry['views'].get('0', {})
    report = view.get('primary', {})
    return dict(id=row['seed'], time=t, last_read=d['read'], last_stamp=d['stamp'], stop=stop,
                active=bool(entry['views']) and (stop is None or t < stop),
                status=view.get('status', 'inactive'), estimated=report.get('status')=='estimated',
                flagged=bool(report.get('above_50')), true_large=entry['actual']['large'],
                extra=entry['actual']['extra'], next_ms=entry['actual']['next_ms'])


def compute():
    pins = {}
    for p in (Path(__file__), ROOT/'COVERAGE.md', ROOT/'kit.json.gz', ROOT/'results.json.gz',
              Path(study.__file__), Path(kit.__file__)):
        study.source(p, pins)
    report = json.loads(gzip.decompress((ROOT/'kit.json.gz').read_bytes()))
    rows = []
    for panel, (template, n) in kit.HISTORIES.items():
        reference = report['rows'][panel]
        sources = []
        for i in range(n):
            name = template.format(i)
            if panel == '1774' and i >= 24:
                name = name.replace('active-', 'select-')
            data = study.source(ROOT.parent/name, pins)
            sources.extend(json.loads(gzip.decompress(data)))
        for r, ref in zip(sources, reference, strict=True):
            timing = row_timing(r, ref)
            if timing:
                rows.append(dict(panel=panel, **timing))
    if any(v != report['pins'][k] for k, v in pins.items() if k in report['pins']):
        raise ValueError('Kit input mismatch')
    return dict(rows=rows, pins=pins)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--record', action='store_true')
    args = p.parse_args()
    result = compute()
    path = ROOT/'coverage.json'
    data = json.dumps(result, allow_nan=False, separators=(',', ':')).encode()+b'\n'
    if args.record:
        with path.open('xb') as out:
            out.write(data)
    elif path.read_bytes() != data:
        raise ValueError('Coverage replay differs')
    for active in (False, True):
        rows = [r for r in result['rows'] if r['active'] == active]
        print(active, len(rows), sum(r['estimated'] for r in rows),
              sum(r['true_large'] for r in rows), sum(r['flagged'] for r in rows))
    for r in result['rows']:
        if r['true_large'] and not r['flagged']:
            print(r)


if __name__ == '__main__':
    main()
