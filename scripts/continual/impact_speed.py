"""CL1498. Offline audit of a terminal-rate practice ablation."""
from pathlib import Path
import json
import numpy as np

from . import impact_speed_trials as trials
from .impact_speed_trials import ROOT, ARMS, prior, practice


def cap_use(rates, cap):
    beyond = abs(np.asarray(rates)) > np.asarray(cap)+1.e-12
    return dict(any=int(beyond.any(axis=1).sum()), axes=beyond.sum(axis=0).tolist())


def condition(rows, material, openings=False):
    pairs = [dict(game=r['game'], id=r['id'], leg=r['leg'], arms=r[material]['arms'])
             for r in rows if not openings or r['leg'] == 0]
    base = prior.report(pairs, ARMS)
    stable = [dict(r, arms={a:dict(legal=all(d['wins']), contact=d['contact'])
                            for a,d in r['arms'].items()}) for r in pairs]
    outcomes = prior.report(stable, ARMS)
    for label, other in (ARMS, ARMS[::-1]):
        base[label]['stable'] = outcomes[label]['legal']
        base[label]['stable_against'] = outcomes[label]['against'][other]
        cuts = [r for r in stable if r['arms'][label]['legal'] and not r['arms'][other]['legal']]
        base[label]['new_launches'] = [len({r['id'] for r in cuts if r['game']//12 == k}) for k in (0, 1)]
        base[label]['robust_only'] = [[r['id'],r['leg']] for r in pairs
                                      if all(r['arms'][label]['wins']) and not any(r['arms'][other]['wins'])]
    both = [[r['arms'][a]['exit'] for a in ARMS] for r in pairs
            if all(r['arms'][a]['exit'] is not None for a in ARMS)]
    delta = [np.subtract(b, a) for a,b in both]
    return dict(n=len(pairs), arms=base, contacts_both=len(delta),
                exit_median_change=np.median(delta, axis=0).tolist() if delta else None)


def decision(medium, openings, complete):
    a, b = (medium['arms'][k] for k in ARMS)
    x, y = (openings['arms'][k] for k in ARMS)
    return dict(complete=complete,
                stable_openings=y['stable'] >= x['stable']+2 and min(y['new_launches']) > 0,
                openings=y['legal'] >= 8,
                nominal=b['against']['alternative']['trimmed'] > 0,
                stable=b['stable_against']['trimmed'] > 0,
                motion=all(b[k][m] <= 1.1*a[k][m] for k in ('issued','measured')
                           for m in ('turns','jerk_speed')))


def summarize(data):
    rows = data['rows']
    order = [(r['game'],r['leg']) for r in rows]
    assert order == sorted(set(order))
    assert len({r['id'] for r in rows}) == len({r['game'] for r in rows})
    stats = {k:dict(all=condition(rows,k), openings=condition(rows,k,True)) for k in ('stock','medium')}
    complete = not data['missing'] and len(rows) == 93 and len({r['id'] for r in rows}) == 24
    gates = decision(stats['medium']['all'], stats['medium']['openings'], complete)
    uses = {}
    for i, (name, path) in enumerate(zip(ARMS, (practice.old.COORDS,practice.COORDS), strict=True)):
        with np.load(path) as f:
            rates = f['coordinates'][:, 5:10]
        uses[name] = dict(practice=cap_use(rates, data['caps']),
                          retrieval=cap_use([r['terminal'][i] for r in rows], data['caps']),
                          fallback=sum(r['fallback'][i] is not None for r in rows))
    return dict(stats=stats, gates=gates, use=uses, decision='test_candidate' if all(gates.values()) else 'stop')


def main():
    files = [trials.OUTPUT, practice.LOG, Path(__file__), Path(prior.__file__)]
    data, log = [json.loads(path.read_text()) for path in files[:2]]
    assert all(prior.digest(k) == v for d in (data,log) for k,v in d['pins'].items())
    assert log['cpu'] == data['practice_cpu']
    doc = summarize(data)
    doc['pins'] = practice.old.pins(files)
    doc['cpu'] = prior.cpu()+data['cpu']+log['cpu']
    with (ROOT/'results.json').open('x') as f:
        json.dump(doc, f, allow_nan=False, separators=(',', ':'))
        f.write('\n')
    print(doc['decision'], doc['gates'], doc['cpu'])


if __name__ == '__main__':
    main()
