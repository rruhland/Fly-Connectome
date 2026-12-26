"""CL1566. Reconstruct the secant decisions and measure separate causal effects."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import motion_witness as model, optical_channels as channels
from . import optical_channels_score as prior, signed_response_archive as archive
from .motion_witness import ROOT


def restore(fit):
    m = model.Witness()
    m.n = fit['n']
    m.gram = np.array(fit['gram'])
    m.cross = np.array(fit['cross'])
    return m


def reconstruct(rows, fit):
    models = dict(online=restore(fit), fixed=restore(fit), cold=model.Witness())
    history = channels.History()
    details = []
    for r in rows:
        x = np.array(r['features']) if r['features'] is not None else None
        assert history.full() == r['gain']
        evidence = r['weight'] * np.array(r['delta'])
        if r['short']:
            predictions = {k: m.predict(x) for k, m in models.items()}
            choose = model.decisions(predictions, evidence, history.full())
            assert models['online'].n == r['n'] and r['choice'] == choose
            effects = prior.measure(r)
            assert tuple(effects) == model.ROLES
            assert effects['rolling']['legal'] == r['paid']
            row = dict(id=r['id'], leg=r['leg'], game=r['game'], gain=r['gain'],
                       n=r['n'], supported=x is not None, choice=choose,
                       detail={**effects, **{k: effects[model.ROLES[i]] for k, i in choose.items()}})
            details.append(row)
        later = r['later']
        if later is not None:
            history.observe(evidence, np.subtract(later, r['key']))
            for name in ('online', 'cold'):
                models[name].observe(x, r['key'], later)
    return details


def sign_test(rows, metric):
    """Report descriptive agreement counts only. Shared writes couple samples."""
    directions = {}
    for bit, name in ((1, 'lookup'), (2, 'phase')):
        events = []
        for r in rows:
            a = r['detail'][name][metric]
            b = r['detail']['rolling'][metric]
            if a != b:
                events.append(dict(id=r['id'], leg=r['leg'], unit_helped=a,
                                   selected=bool(r['choice']['online'] & bit)))
        directions[name] = dict(n=len(events), correct=sum(e['unit_helped'] == e['selected']
                                                           for e in events), events=events)
    return directions


def summarize(rows):
    roles = {}
    for name in rows[0]['detail']:
        sample = [r['detail'][name] for r in rows]
        roles[name] = dict(**{k: sum(s[k] for s in sample) for k in
                              ('legal', 'stable', 'contact', 'issued', 'measured', 'rates', 'travel')},
                           first=sample[0]['legal'], early=sum(s['legal'] for s in sample[:5]),
                           vs_rolling=prior.contrast(rows, name, 'rolling'))
    directional = {k: sign_test(rows, k) for k in ('legal', 'stable')}
    possible = {k: sum(any(r['detail'][a][k] for a in model.ROLES[:4]) for r in rows)
                for k in ('legal', 'stable')}
    return dict(n=len(rows), supported=sum(r['supported'] for r in rows),
                independent=sum(r['choice']['online'] in (1, 2) for r in rows),
                update_changes=sum(r['choice']['online'] != r['choice']['fixed'] for r in rows),
                directional=directional, possible=possible, roles=roles,
                online={k: prior.contrast(rows, 'online', k)
                        for k in ('unit', 'rolling', 'fixed', 'cold', 'tied', 'swapped')})


def run():
    start = process_time()
    path = ROOT/'trials.json.gz'
    data = archive.read(path)
    assert all(archive.digest(k) == v for k, v in data['pins'].items())
    groups = {k: reconstruct(v, data['prior']) for k, v in data['groups'].items()}
    stats = {k: summarize(v) for k, v in groups.items()}
    files = [path, Path(__file__), Path(model.__file__), Path(prior.__file__),
             Path(channels.__file__), Path(archive.__file__)]
    pins = {str(p.resolve().relative_to(Path.cwd())): archive.digest(p) for p in files}
    report = dict(stats=stats, details=groups, pins=pins, native_cpu=data['cpu'],
                  score_cpu=process_time()-start)
    with (ROOT/'results.json').open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    for k, g in stats.items():
        print(k, g['independent'], g['update_changes'], g['possible'], g['directional'])
        for name, s in g['roles'].items():
            print(name, *(round(s[a], 3) for a in ('legal', 'stable', 'first', 'early',
                                                    'issued', 'measured', 'travel')))
        print(g['online'])


if __name__ == '__main__':
    run()
