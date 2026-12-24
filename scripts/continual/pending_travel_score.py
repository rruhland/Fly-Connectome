"""CL918. Matched movement differences and held-reference predictions."""
from pathlib import Path
from time import process_time

import numpy as np

from . import pending_travel as fit, desk_play_fit as desk, ready_response as bounce
from . import travel_calibration as table, stroke_replication as archive
from .travel_calibration import worker, digest, load
from .pending_travel import ROOT

COUNT = desk.base.STEP


def transfer(games):
    m = fit.Response(fit.GENERIC, 1)
    for g in games:
        for p in g['points']:
            q = np.degrees([o[2][1:4] for o in p['obs'][::2]])
            refs = np.degrees([o[3][1:4] for o in p['obs'][::2]])
            m.begin()
            for i, x in enumerate(q):
                m.observe(x)
                if i+1 < len(q):
                    m.issue(refs[i+1]-refs[0])
    return m.weights[0]


def tape(r):
    tr = [x for x in r['trace'] if x['started']]
    q = np.array([x['measured'][1:4] for x in tr])
    u = np.array([x['issued'][1:4] for x in tr])
    if not tr:
        return None
    q = np.round(q/COUNT)*COUNT
    return q-q[0], u-r['prefix']['origin'][1:4]


def simulated(files, prior):
    histories, effects, missing = [], [], []
    for g in range(4):
        data = load(bounce.path(g), files)['rows']
        for r in data:
            if r['role'] != 'cold' or r['level'] is None:
                continue
            uid = r['seed']
            other, = [s for s in data if s['role'] == 'warm' and s['seed'] == uid]
            if tape(r) is None:
                assert tape(other) is None
                missing.append(uid)
                continue
            q, u = (np.stack(pair) for pair in zip(tape(r), tape(other), strict=True))
            for j, role in enumerate(('cold', 'warm')):
                m = fit.models(prior)
                histories.append(dict(id=uid, role=role, lag=g % 2, rows=fit.predict(q[j], u[j], m),
                    posterior=m['table'].posterior().tolist()))
            i = int(np.flatnonzero((u[0] != u[1]).any(1))[0])
            effects.append(dict(id=uid, lag=g % 2, **fit.effect(q, u, prior, i)))
    return histories, effects, missing


def table_effects(files, prior):
    rows = []
    for slot in range(4):
        for r in load(table.ROOT/f'case-{slot}.json.gz', files)['rows']:
            if r['game'] < 8:
                continue
            u = np.degrees(np.cumsum(np.array(r['u'])*r['stride'], axis=1)[:, 1::2, 1:4])
            for weak, movements in enumerate(r['q']):
                q = np.degrees(np.array(movements)[:, ::2, 1:4])
                q = COUNT*np.rint(q/COUNT)
                rows.append(dict(id=r['id'], weak=weak, leg=r['leg'], **fit.effect(q, u, prior, 0)))
    return rows


def average(records):
    records = [rs for rs in records if rs]
    if not records:
        return dict(n=0, groups=0)
    result = {}
    for k in records[0][0]['predictions']:
        x = [np.array([r['predictions'][k] for r in rs]) for rs in records]
        y = [np.array([r['observed'] for r in rs]) for rs in records]
        mae = [float(abs(a-b).mean()) for a, b in zip(x, y, strict=True)]
        mask = abs(np.vstack(y)) >= COUNT-1.e-9
        correct = (np.vstack(x)*np.vstack(y)) > 0.
        result[k] = dict(mae=float(np.mean(mae)), correct=int(correct[mask].sum()))
    return dict(n=sum(map(len, records)), groups=len(records), resolved=int(mask.sum()), result=result)


def summary(histories):
    return {k: average([[r for r in h['rows'] if r['kind'] == kind and r['t'] < stop] for h in histories])
            for k, kind, stop in [('opening', 'next', 5), ('all', 'next', np.inf), ('pending', 'pending', np.inf)]}


def passed(s):
    if s['groups'] < 3:
        return False
    a = s['result']
    return (a['table']['mae'] <= .90*a['commands']['mae']
            and all(a['table']['mae'] < a[k]['mae'] for k in ('generic', 'rotated')))


def main():
    start = process_time()
    files = {Path(__file__), ROOT/'PROTOCOL.md', desk.base.GAIN}
    files.update(Path(m.__file__) for m in (fit, fit.old, desk, desk.base, bounce, table, archive))
    prior = transfer(load(archive.PRACTICE, files)['games'])
    hist, effects, missing = simulated(files, prior)
    real, sha = desk.read()
    m = fit.models(prior)
    h = [dict(id=r.index, rows=fit.predict(r.q*COUNT, r.u*COUNT, m),
              posterior=m['table'].posterior().tolist()) for r in real[10:]]
    other = table_effects(files, prior)
    stats = dict(real=summary(h), bounce=summary(hist),
        cold=summary([g for g in hist if g['role'] == 'cold']),
        warm=summary([g for g in hist if g['role'] == 'warm']),
        bounce_effect=average([[r] for r in effects]), table_effect=average([[r] for r in other]))
    for k, s in stats.items():
        for name, row in ([(k, s)] if k.endswith('effect') else s.items()):
            print(k, name, row['n'], row.get('resolved'),
                  {a: round(b['mae'], 5) for a, b in row.get('result', {}).items()})
    gates = {k: passed(stats[k]['pending']) for k in ('real', 'bounce')}
    for k in ('table_effect', 'bounce_effect'):
        r = stats[k]['result']
        gates[k] = all(r['table']['mae'] < r[z]['mae'] for z in ('generic', 'commands', 'rotated'))
    worker._write(ROOT/'results.json.gz', dict(stats=stats, gates=gates, prior=prior.tolist(),
        source=desk.base.PUBLIC, sha=sha, history=hist, missing=missing, effects=effects, real=h,
        table=other, cpu=process_time()-start, pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    main()
