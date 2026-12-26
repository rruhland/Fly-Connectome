"""CL1562. Simulator-free verification and paired credit for optical lessons."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import optical_channels as skill, signed_response_archive as archive
from .optical_channels import ROOT


def measure(r):
    labels = list(r['doses'])
    assert [t['dz'] for t in r['trials']] == [0., -.001, .001]
    u, q = map(np.asarray, (r['rates'], r['q']))
    assert np.all(np.isfinite(q)) and np.max(abs(u)) <= .8
    assert np.all(u[:, :skill.K] == u[:1, :skill.K])
    assert np.all(q[:, :skill.K+1] == q[:1, :skill.K+1])
    n = min(r['steps'])
    assert r['checked'] > skill.K and n > skill.K + 2
    issued = np.abs(np.diff(u[:, :n], axis=1)).sum((1, 2))
    measured = np.abs(np.diff(q[:, :n], n=2, axis=1)).sum((1, 2))
    rates = np.abs(u[:, :n]).sum((1, 2))
    travel = np.abs(np.diff(q[:, :n], axis=1)).sum((1, 2))
    result = {}
    for i, name in enumerate(labels):
        award = [t['legal'][i] for t in r['trials']]
        error = skill.error(np.array(r['key']), r['later'], np.array(r['delta']),
                            r['weight'], r['doses'][name])
        result[name] = dict(legal=award[0], stable=all(award), award=award,
                            contact=r['trials'][0]['hit'][i], optical=error,
                            issued=float(issued[i]), measured=float(measured[i]),
                            rates=float(rates[i]), travel=float(travel[i]))
    return result


def contrast(short, active, reference):
    pairs = [(r['detail'][active], r['detail'][reference]) for r in short]
    signed = [int(a['stable'])-int(b['stable']) for a, b in pairs]
    return dict(save=sum(a['legal'] and not b['legal'] for a, b in pairs),
                lost=sum(b['legal'] and not a['legal'] for a, b in pairs),
                robust_save=sum(a['stable'] and not b['legal'] for a, b in pairs),
                robust_lost=sum(b['stable'] and not a['legal'] for a, b in pairs),
                stable_gain=signed.count(1), stable_loss=signed.count(-1),
                first=signed[0], early=sum(signed[:5]))


def panel(data):
    rows = data['rows']
    details = []
    for i, r in enumerate(rows):
        if not r['short']:
            continue
        source = r['source']
        if source is not None:
            assert source < i and rows[source]['later'] is not None
            source = {k: rows[source][k] for k in ('id', 'leg', 'paid', 'short')}
        detail = measure(r)
        assert detail['rolling']['legal'] == r['paid']
        details.append(dict(id=r['id'], leg=r['leg'], index=i, source=source,
                            detail=detail, gain=r['gain'], omit=r['doses']['omit'][0]))
    stats = {}
    for role in details[0]['detail']:
        sample = [r['detail'][role] for r in details]
        summary = {k: sum(v[k] for v in sample)
                   for k in ('contact', 'legal', 'stable', 'issued', 'measured', 'rates', 'travel')}
        errors = [v['optical'] for v in sample if v['optical'] is not None]
        summary.update(first=sample[0]['legal'], early=sum(v['legal'] for v in sample[:5]),
                       optical=float(np.mean(errors)) if errors else None,
                       vs_rolling=contrast(details, role, 'rolling'))
        stats[role] = summary
    saves = [r for r in details if r['detail']['rolling']['stable'] and not r['detail']['raw']['legal']]
    return dict(cues=len(rows), eligible=len(details), missing=sum(r['later'] is None for r in rows),
                short_missing=sum(r['detail']['rolling']['optical'] is None for r in details),
                nominal=sum(r['paid'] for r in rows), stats=stats,
                restored=contrast(details, 'rolling', 'omit'), robust_saves=len(saves),
                phase_kept=sum(r['detail']['phase']['stable'] for r in saves),
                lookup_kept=sum(r['detail']['lookup']['stable'] for r in saves),
                split={k: contrast(details, 'split', k) for k in ['rolling', 'unit', 'frozen'] if k in stats},
                details=details)


def run():
    start = process_time()
    path = ROOT/'trials.json.gz'
    data = archive.read(path)
    assert all(archive.digest(k) == v for k, v in data['pins'].items())
    groups = {name: panel(g) for name, g in data['groups'].items()}
    example = measure(data['example'])
    files = [path, Path(__file__), Path(skill.__file__), Path(archive.__file__)]
    pins = {str(p.resolve().relative_to(Path.cwd())): archive.digest(p) for p in files}
    report = dict(groups=groups, example=example, pins=pins, native_cpu=data['cpu'],
                  score_cpu=process_time()-start)
    with (ROOT/'results.json').open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    print({k: r['award'] for k, r in example.items()})
    for k, g in groups.items():
        print(k, g['eligible'], g['robust_saves'], g['phase_kept'], g['lookup_kept'],
              {name: (s['legal'], s['stable']) for name, s in g['stats'].items()})


if __name__ == '__main__':
    run()
