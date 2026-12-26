"""CL1606. Test pre-activation actuator recognition at matched resting poses."""
import csv
import gzip
from hashlib import sha256
from io import StringIO
from itertools import product
import json
from pathlib import Path
import subprocess

import numpy as np

from . import body_order as prior, ready_transient as transient
from .body_order import mem, src, law, fork, ref
from .response_revisit import STEP, audit

ROOT = Path('artifacts/cl1606_ready_transient')
CONTROLS = ('address', 'equal', 'fixed', 'local', 'pooled', 'latest')
MODES = ('ready', 'reverse', *CONTROLS)


class Prepared(mem.Memory):
    """Start CL1602 attention with the likelihood of an observed Ready motion."""
    def __init__(self, reverse=False):
        super().__init__('address')
        self.reverse = reverse

    def prepare(self, command, encoder):
        self.preparation = command, encoder

    def begin(self):
        super().begin()
        w, _ = self.select()
        self.key = -transient.penalty(*self.preparation, w)
        if self.reverse:
            self.key[1:] = self.key[:0:-1].copy()


def preparation(e, z):
    """Recreate the original public prefix, then exchange the physical response."""
    prep = z['prefix']['prep']
    assert len(prep) == 60
    u = np.array([t['issued'] for t in [z['idle'][-1], *prep]])/STEP
    p = np.array(e['r']['params'], float)
    p[110:115] = u[0]
    arms = (p, mem.exchange(p))
    q = np.stack([np.floor(audit.archive.measured(a, u[1:])[:, 1:4]/STEP+.5) for a in arms])
    actual = np.array([t['encoder'][1:4] for t in prep]+[z['trace'][0]['encoder']])/STEP
    np.testing.assert_array_equal(q[0], actual)
    np.testing.assert_array_equal(q[0, [0, -1]], q[1, [0, -1]])
    np.testing.assert_array_equal(q[:, -1], np.broadcast_to(
        np.floor(audit.archive.measured(np.array(e['r']['params']), e['tape'])[0, 1:4]/STEP+.5),
        (2, 3)))
    u = u[:, 1:4]
    assert abs(np.diff(u, axis=0)).max() <= 2 and abs(u).max() <= 34
    gap = abs(q[0]-q[1])
    varied = np.flatnonzero(gap.any(1))
    return u, q, dict(seed=z['seed'], group=e['r']['group'], offer=e['r']['offer'],
        panel=e['panel'], u=u.astype(int).tolist(), q=q.astype(int).tolist(),
        travel=abs(u[-1]-u[0]).astype(int).tolist(), peak=gap.max(0).astype(int).tolist(),
        first=int(varied[0]) if len(varied) else None, different=len(varied))


def desk(pins):
    logs = mem.brake.response.logs
    raw = logs.recorded()
    pins[logs.SOURCE] = sha256(raw.encode()).hexdigest()
    optical = logs.SOURCE.replace('readings.csv', 'optical.csv')
    data = subprocess.check_output(['git', 'show', optical])
    pins[optical] = sha256(data).hexdigest()
    samples = list(csv.DictReader(StringIO(data.decode())))
    result = []
    for key, tape in logs.read(StringIO(raw)):
        earlier = [r for r in samples if r['id'] == key and float(r['read_ms']) < 0]
        result.append(dict(activation=int(key), before=sum(t < 0 for t, _, _ in tape),
            optical=len(earlier), first=np.rint(np.array(tape[0][1])/STEP).astype(int).tolist()))
    assert len(result) == 18
    return result


def common_motion(readers, e, row, u, q):
    """Learn all candidates from the exact same original active actions."""
    r = e['r']
    p = mem.exchange(r['params']) if row['arm'] else np.array(r['params'])
    a = e['tape'].copy()
    base = row['table']['address']
    a[:, 1:4] = base['commands']
    enc = STEP*np.floor(audit.archive.measured(p, a)[:, 1:4]/STEP+.5)
    results = {}
    for name, model in readers.items():
        if isinstance(model, Prepared):
            model.prepare(u, q)
        model.begin()
        if row['active']:
            for i in range(r['start'], len(a)):
                model.read(enc[i])
                model.accept(STEP*(a[i, 1:4]-a[i-1, 1:4]))
        stats = model.finish(row['offer'])
        if name == 'address':
            for k, value in stats.items():
                assert value == base[k]
        results[name] = dict(errors=stats['errors'][:6], keys=stats['keys'],
                             initial=stats['weights'][0] if row['active'] else [])
    return results


def one_layout(sim, batch, prep, layout, w, archive):
    actors = dict(address=mem.Memory('address'), ready=Prepared(), reverse=Prepared(True),
                  delete=mem.Memory('delete'))
    readers = dict(ready=Prepared(), address=mem.Memory('address'), reverse=Prepared(True),
                   pooled=mem.Memory('pooled'), latest=prior.Latest('last'))
    for j, ((e, z), (u, quantized, _)) in enumerate(zip(batch, prep, strict=True)):
        q = quantized[layout[j//2]]
        for name in ('ready', 'reverse'):
            actors[name].prepare(u, q)
        row = mem.run(sim, actors, layout, e, z, w)
        orig = archive[row['panel'], layout, row['seed']]
        for name in ('address', 'delete'):
            assert row['table'][name] == orig['table'][name]
        row['common'] = common_motion(readers, e, orig, u, q)
        record = row['table']
        row['table'] = {k:orig['table'][k] if k in CONTROLS else record[k] for k in MODES}
        row['start'] = e['r']['start']
        for x in row['table'].values():
            # The full early forecast comparison is separately replayed above.
            weights = x.pop('weights')
            x['initial'] = weights[0] if weights else []
            x.pop('errors')
            if row['active']:
                changed = np.flatnonzero(np.any(np.array(x['commands']) !=
                     record['address']['commands'], axis=1))
                x['edit'] = int(changed[0]-row['start']) if changed.size else None
        yield row


def summary(rows, mode):
    entries = [r['table'][mode] for r in rows]
    hits = np.array([v['hits'] for v in entries])
    result = dict(offers=len(rows), hits=int(hits.sum()), active=sum(r['active'] for r in rows),
        attempts=[sum(v['hits'] for r, v in zip(rows, entries) if r['offer']==i) for i in range(6)],
        reached=[int((hits >= k).sum()) for k in (1, 2, 3, 4, 8)],
        median=float(np.median(hits)), tail=max(x['motion']['hold_deg'] for x in entries if x['motion']))
    for outcome in ('issued', 'measured'):
        vals = [x['motion'][outcome] for x in entries if x['motion']]
        result[outcome] = dict(rapid=sum(x['rapid'] for x in vals),
            speed=float(np.median([x['speed'] for x in vals])),
            jerk=float(np.median([x['jerk_per_speed'] for x in vals])))
    diff = hits-np.array([r['table']['ready']['hits'] for r in rows])
    result['ready_gain'] = int(np.maximum(-diff, 0).sum())
    result['ready_loss'] = int(np.maximum(diff, 0).sum())
    result['omit'] = [int(-sum(d for r, d in zip(rows, diff) if r['group'] != g)) for g in range(4)]
    if mode in rows[0]['common']:
        errors = np.concatenate([r['common'][mode]['errors'] for r in rows if r['active']])
        result['early'] = float(errors.mean())
        result['axis_mae'] = errors.mean(0).tolist()
    same, other = [], []
    for r, item in zip(rows, entries):
        arm = np.array([r['layout'][k//2] for k in item['keys']])
        if r['active'] and len(set(arm)) == 2:
            w = np.array(item['initial'][1:])
            def mean_group(group):
                # A uniform weight remains identical for unequal group sizes.
                return group[0] if np.ptp(group) == 0 else group.mean()
            same.append(mean_group(w[arm==r['arm']]))
            other.append(mean_group(w[arm!=r['arm']]))
    if same:
        gap = np.subtract(same, other)
        result['recognition'] = dict(n=len(gap), correct=int((gap>0).sum()),
            ties=int((gap==0).sum()), same=float(np.mean(same)), other=float(np.mean(other)))
    return result


def main():
    path = prior.ROOT/'results.json.gz'
    old = json.loads(gzip.decompress(path.read_bytes()))
    files = [Path(k) for k in old['pins'] if ':' not in k]
    assert all(old['pins'][k]==v for k, v in src.pins(files).items())
    files += [ROOT/'PROTOCOL.md', path, *(Path(m.__file__) for m in (prior, mem, transient)),
              Path(__file__)]
    archive = {(r['panel'], tuple(r['layout']), r['seed']): r for r in old['rows']}
    w = np.array(json.loads((mem.TRAIN/'fit.json').read_bytes())['models']['free']['w'])
    rows, prefixes = [], []
    with law.runtime(fork) as sim:
        for panel, batch in mem.dataset(files):
            prep = [preparation(e, z) for e, z in batch]
            prefixes.extend(t[-1] for t in prep)
            for layout in product((0, 1), repeat=3):
                rows.extend(one_layout(sim, batch, prep, layout, w, archive))
            print(panel, prefixes[-1]['group'], ref.job.cpu(), flush=True)
    assert len(rows) == len(archive) == 384
    panels = dict(all=rows, primary=[r for r in rows if tuple(r['layout']) in mem.ARMS and r['offer']>=4],
                   final=[r for r in rows if r['offer']>=4])
    stats = {k:{m:summary(roster, m) for m in MODES} for k, roster in panels.items()}
    pins = src.pins(files)
    hardware = desk(pins)
    for name, value in stats['primary'].items():
        print(name, value['hits'], value.get('early'), value.get('recognition'))
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(pins=pins, stats=stats, prefixes=prefixes, rows=rows,
            desk=hardware, cpu=ref.job.cpu()), allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()
