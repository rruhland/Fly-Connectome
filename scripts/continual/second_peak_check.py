"""CL1436 independent replay and event-identity audit on cached detections."""
from collections import Counter
from hashlib import sha256
from math import sqrt
import json
from pathlib import Path
from statistics import mean
from time import process_time

from . import second_peak as review, second_peak_score as bench


def audit(rows, period):
    for i in range(0, len(rows), 7):
        history = [review.observe(r['marks'], period) for r in rows[i:i+7]]
        for row, value, prediction in zip(rows[i:i+7], history, review.forecast(history), strict=True):
            assert json.loads(json.dumps(value)) == row['value']
            assert prediction == row['prediction']
        for j in (i, i+1):
            assert rows[j]['prefix'] == rows[j+2]['prefix']
    active = [r for r in rows if r['j'] < 6]
    seen = [r for r in active if 'second' in r['value']]
    shift = [abs(r['value']['peak2']*period - r['peak2']) for r in seen]
    margins = []
    for r in active:
        if 'first' in r['value']:
            marks = r['marks']
            i = next(i for i in range(r['value']['peak1']+1, len(marks))
                     if 'ratio' in review.passive_view.History().observe(marks[:i+1]))
            second_contact = r['peak2'] - r['e1']*r['e2']*sqrt(2*r['h']/bench.G)
            # Latest possible end of an exposure, in the same delayed clock.
            margins.append(1000*(second_contact - i*period) - 11.5)
    host = [v+11.5-40 for v in margins]
    return dict(late_at_host=sum(v <= 0 for v in host), min_host_ms=min(host),
                uncertain_prefix=sum(v <= 0 for v in margins), min_prefix_ms=min(margins),
                issues=dict(Counter(r['value']['issue'] for r in active if 'issue' in r['value'])),
                wrong_by_over_one_period=sum(v > period for v in shift),
                worst_peak_ms=1000*max(shift) if shift else None,
                mean_absolute_second_error=mean(abs(r['e2']-r['value']['second']) for r in seen)
                                           if seen else None,
                missing_sensitivity=sum(r['value']['limits'] is None for r in seen))


def main():
    path = bench.ROOT/'results.json'
    results = json.loads(path.read_text())
    for name, digest in results['pins'].items():
        assert sha256(Path(name).read_bytes()).hexdigest() == digest
    stats = {}
    for label, rows in results['rows'].items():
        assert len(rows) == 56
        assert bench.scores(rows) == results['summaries'][label]
        stats[label] = audit(rows, int(label)/1000)
    pins = {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), path)}
    output = dict(stats=stats, pins=pins, cpu=process_time())
    (bench.ROOT/'audit.json').write_text(json.dumps(output, allow_nan=False)+'\n')
    print(output)


if __name__ == '__main__':
    main()
