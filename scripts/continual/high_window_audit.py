"""CL1951. Public-only reissue, source verification and paired scores."""
from pathlib import Path
import json
import numpy as np

from . import high_window_panel as panel, high_window_player as drive
from . import high_window_paths as paths, high_window_native as native
from . import rally_reuse_screen as source, rally_reuse_score as metrics, intercept_memory as memory
from .high_window_panel import ROLES, ROOT, control, practice

REPORT = ROOT / 'results.json'


def branch(row, role):
    return row['branches'][row['index'][role]]


def tape(row, role):
    action = branch(row, role)
    return np.array(row['traces'][action['which']]['prefix']+action['tape'])


def measured(row, role):
    action = branch(row, role)
    x = row['traces'][action['which']]['q']
    return x if action['reason'] else x[:-1]+action['q'][:46]


def scores(row, role):
    b = branch(row, role)
    if b['reason']:
        return [False]*3, False
    return [g['win'] for g in b['grades']], b['grades'][0]['hit']


def ordinary(bank, m, ref, limits):
    f, revision = np.array(m['f']), m['revision']
    old = memory.read(bank, f, ref, limits)
    if revision['length'] > 4 or not revision['changed']:
        return old
    novel = f+revision['gain']*(revision['weight']*np.array(revision['delta']))
    u = memory.read(bank, novel, ref, limits)
    u[4:8] += (u[:4]-old[:4]).mean(0)
    u[:4] = old[:4]
    return np.clip(u, -.8, .8)


def audit(data, ident):
    old = source.read(source.PRACTICE)['games']
    games = source.read(source.HISTORY[ident])['games']
    pairs = drive.train(old)
    models = {r: panel.Predictor(pairs, r) for r in ROLES[1:]}
    limits = np.array(data['limits'])
    with np.load(practice.teacher.BANK) as z:
        bank = z['keys'], z['codes']
    prior = (*source.bank(), None)
    previous = set(g['points'][0]['card']['id'] for g in old)
    assert previous.isdisjoint(g['points'][0]['card']['id'] for g in games)
    expected = [(i, j, g) for i, g in enumerate(games) for j in range(1, len(g['requests']))]
    checked = labels = 0
    for row, (i, j, g) in zip(data['rows'], expected, strict=True):
        m, start = row['m'], row['start']
        p, = g['points']
        obs = p['obs']
        r = g['requests'][j]
        assert (m['panel'], m['i'], m['j'], m['uid'], m['f'], m['revision']) == (
            ident, i, j, p['card']['id'], r['choice']['f'], r['revision'])
        assert start == g['requests'][j-1]['recovery']+4
        credit, t = m['credit'], m['t']
        assert r['tick'] == t and credit == next(k for k in range(start, t) if obs[k][0])
        ref = np.array(obs[credit][3][:5])
        pre = np.array(p['actions'][start:credit])[:, :5]
        late = ordinary(prior, m, ref, limits)
        verified = min(46, r.get('recovery', t+46)-t, len(p['actions'])-t)
        np.testing.assert_array_equal(late[:verified], np.array(p['actions'][t:t+verified])[:, :5])
        np.testing.assert_array_equal(tape(row, 'base'), np.vstack((pre, np.zeros((t-credit, 5)), late)))
        np.testing.assert_allclose(measured(row, 'base')[:t-start+1], [o[2][:5] for o in obs[start:t+1]],
                                   atol=1.e-7, rtol=0.)
        for role, model in models.items():
            if j == 1:
                model.begin()
            detail = row['details'][role]
            assert detail['n'] == len(model.examples[0])
            if role == 'carry':
                assert len(model.examples[0]) == len(pairs[0])+labels
            actor = control.Preparation(ref, limits, model, 'first' if role == 'first' else 'early')
            prefix = np.array([actor.write(o[1]) for o in obs[credit:t]])
            if actor.packet is not None:
                np.testing.assert_array_equal(detail['prediction'], model.raw)
                labels += int(role == 'carry')
            else:
                assert detail['prediction'] is None
            use = actor.finish(m['f']) and role != 'merge'
            assert use == detail['active'] and actor.sign == detail['sign']
            f = np.array(m['f'])
            u = (drive.movement(drive.code(bank, f), actor.state, limits, lag=1.) if use else
                 drive.rejoin(late, actor.state-ref, f, limits))
            proposed = np.vstack((pre, prefix, u))
            np.testing.assert_array_equal(tape(row, role), proposed)
            assert abs(proposed).max() <= .8
        checked += sum(len(v['grades']) for v in row['branches'])
        for b in row['branches']:
            if b['reason']:
                assert not b['grades']
                continue
            assert len(b['grades']) == 3 and all(not a['win'] or a['hit'] for a in b['grades'])
            np.testing.assert_allclose(row['traces'][b['which']]['q'][-1], b['q'][0], atol=1.e-9, rtol=0.)
        o = p['placements']['delivered'][j]
        assert scores(row, 'base')[0][0] == o['near_landed'] == m['won']
        assert scores(row, 'base')[1] == (o['near_contact'] is not None)
    assert checked == data['checked']
    return dict(checks=checked, earlier_labels=labels, reissued=len(expected)*len(ROLES))


def motion(rows, role):
    points = []
    for r in rows:
        n = min(len(measured(r, name)) for name in ROLES)
        if n < 4:
            continue
        q = measured(r, role)[:n]
        points.append(dict(actions=tape(r, role)[:n-1], obs=[[None, None, x] for x in q]))
    return dict(n=len(points), **metrics.motion([dict(points=points)]))


def comparison(rows, role):
    old, old_hits = map(np.array, zip(*(scores(r, 'base') for r in rows)))
    y, hit = map(np.array, zip(*(scores(r, role) for r in rows)))
    before, now = old[:, 0], y[:, 0]
    held = y.all(axis=1)
    high = np.asarray([r['m']['f'][1] > 1.20 for r in rows])
    active = np.asarray([r['details'][role]['active'] for r in rows])
    early = np.asarray([r['m']['i'] < 6 for r in rows])
    index = np.asarray([r['index'][role] for r in rows])
    fixed = np.asarray([r['index']['fixed'] for r in rows])
    usec = [r['details'][role].get('us', 0.) for r in rows]
    changes = []
    for r, win, previous, stable, h in zip(rows, now, before, held, old_hits, strict=True):
        if win == previous:
            continue
        m = r['m']
        change = dict(i=m['i'], j=m['j'], win=bool(win), stable=bool(stable), hit_before=bool(h))
        if win:
            g = branch(r, role)['grades'][0]
            change.update(radius=g['exit'][8], depart=g['exit'][2:5], landing=g['landing'])
        changes.append(change)
    return dict(n=len(rows), touched=int(hit.sum()), legal=y.sum(axis=0).tolist(), changed=int(sum(index != 0)),
                high=dict(n=int(high.sum()), legal=int(sum(now & high)), stable=int(sum(held & high))),
                first_six=dict(n=int(early.sum()), legal=int(sum(now & early))),
                gains=int(sum(now & ~before)), losses=int(sum(~now & before)), active=int(sum(active)),
                stable=int(sum(held)), stable_gains=int(sum(held & ~old.all(axis=1))),
                stable_saves=int(sum(held & ~before)), stable_lost=int(sum(~held & old.all(axis=1))),
                untouched_saves=int(sum(now & ~old_hits)), vs_fixed=int(sum(index != fixed)),
                changed_awards=changes, guard=sum(bool(branch(r, role)['reason']) for r in rows),
                us=np.percentile(usec, [50, 95, 100]).tolist(), motion=motion(rows, role))


def calibration(data):
    result = {}
    rows = data['rows']
    wins = np.array([r['m']['won'] for r in rows])
    for label in ('early', 'first', 'on_read'):
        for k in range(2 if label == 'early' else 1):
            new = wins.copy()
            moving = active = 0
            for i, r in enumerate(rows):
                b = r['branches'].get(label)
                if b is not None:
                    moving += 1
                    active += int(b['active'])
                    new[i] = not b['reason'] and b['trials'][k if b['active'] else 0]['grades'][0]['win']
            result[label+('_no_lag' if k else '')] = dict(before=int(sum(wins)), after=int(sum(new)),
                prepared=moving, active=active, gains=int(sum(new & ~wins)), losses=int(sum(~new & wins)))
    return result


def ceilings(rows):
    def any_grade(b, key, all_heights=False):
        if b['reason']:
            return False
        return any(all(g[key] for g in t['grades'][:3 if all_heights else 1]) for t in b['trials'])
    return {label: dict(contact=sum(any_grade(r['branches'][label], 'hit') for r in rows),
                        won=sum(any_grade(r['branches'][label], 'win') for r in rows),
                        stable=sum(any_grade(r['branches'][label], 'win', True) for r in rows))
            for label in ('first', 'wait', 'rear')}


def calculate(panels):
    files = {Path(m.__file__) for m in (source, metrics, memory, control, drive, practice, native, panel,
                                        paths, practice.teacher)}
    files.update((Path(__file__), practice.teacher.BANK, *source.TRAIN, source.PRACTICE,
                  paths.TRAJECTORIES, paths.SHIFT, native.optical.OUT, native.PILOT, practice.OUT,
                  ROOT/'calibrate.json.gz'))
    files.update(source.HISTORY[ident] for ident in panels)
    files.update(ROOT/f'panel_{ident}.json.gz' for ident in panels)
    assert source.digest(panel.PLAN) == panel.LOCK and source.digest(paths.PLAN) == paths.LOCK
    for path in tuple(files):
        if path.parent == ROOT and path.name.endswith('.json.gz'):
            previous = source.read(path)['pins']
            assert all(source.digest(p) == h for p, h in previous.items())
            files.update(map(Path, previous))
    summary = {}
    for ident in panels:
        data = source.read(ROOT/f'panel_{ident}.json.gz')
        summary[str(ident)] = dict(audit=audit(data, ident),
            results={r: comparison(data['rows'], r) for r in ROLES})
    pilot = source.read(native.PILOT)['rows']
    plan = {str(ident): ceilings([r for r in pilot if r['m']['panel'] == ident]) for ident in (909, 914)}
    return dict(panels=summary, oracle=plan, calibration=calibration(source.read(ROOT/'calibrate.json.gz')),
                pins=source.pins(files))


if __name__ == '__main__':
    import sys
    selected = [int(x) for x in sys.argv[1:]] or [914]
    out = calculate(selected)
    with REPORT.open('x') as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write('\n')
    print(paths.cpu())
