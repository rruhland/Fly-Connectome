"""CL1964. Verify the diagnostic and public actors and summarize reach."""
from pathlib import Path
import json
import numpy as np

from . import rally_rebuild_front_trial as trial, rally_rebuild_front_net as net
from . import rally_rebuild_front_pilot as play, rally_rebuild_score as prior
from .rally_rebuild_front_fit import ROOT, TRAJECTORIES, SHIFT, pins, read, cpu
from .rally_rebuild_score import branch, checked

REPORT = ROOT/'results.json'


def stats(rows, name):
    b = [branch(r, name) for r in rows]
    results = np.array([[g['win'] for g in entry['grades']] if entry['grades'] else [False]*3 for entry in b])
    relevant = [entry['grades'][0] for entry in b if entry['grades'] and entry['grades'][0]['hit']]
    return dict(touch=len(relevant), legal=results.sum(0).tolist(), stable=int(results.all(1).sum()),
                guards=sum(bool(entry['reason']) for entry in b),
                median_radius_mm=float(1000*np.median([g['radius'] for g in relevant])) if relevant else None,
                median_lift=float(np.median([g['exit'][4] for g in relevant])) if relevant else None)


def attempts(rows):
    summary = {k: stats(rows, k) for k in rows[0]['index']}
    timing = []
    for r in rows:
        m = r['m']
        leads, wins, stable, errors = [], [], [], []
        target = r['details']['target']
        for name, onset in zip(trial.STARTS, r['details']['onset'], strict=True):
            leads.append(m['first']-onset)
            b = branch(r, name+'_zero')
            wins.append(bool(b['grades'] and b['grades'][0]['win']))
            stable.append(bool(b['grades'] and all(g['win'] for g in b['grades'])))
            errors.append(target[1]-b['q'][round(target[10])][1] if len(b.get('q', [])) > round(target[10]) else None)
        timing.append(dict(i=m['i'], j=m['j'], leads=leads, nominal=wins, stable=stable, shoulder_error=errors))
    return dict(summary=summary, timing=timing)


def verify_diagnostic(panel, games, archive, net_rows, trial_rows, arm, shift, limits):
    measurements = [r for r in archive if r['panel'] == panel and not r['won']]
    assert len(measurements) == len(trial_rows) == len(net_rows)
    for m, row, modified in zip(measurements, trial_rows, net_rows, strict=True):
        p, = games[m['i']]['points']
        start = games[m['i']]['requests'][m['j']-1]['recovery']+4
        assert m['uid'] == p['card']['id'] == row['m']['uid']
        assert modified['m'] == row['m'] and row['start'] == modified['start'] == start
        target = trial.teacher.solve(arm, shift, limits, m)
        np.testing.assert_array_equal(target, row['details']['target'])
        for role, commands in trial.trials(m, p, start, limits, target).items():
            np.testing.assert_array_equal(commands, branch(row, role)['tape'])
        for magnitude in net.ANGLES:
            code = target.copy()
            code[4] -= magnitude*np.sign(code[0])
            commands = trial.schedule(m, start, p, limits, code, 0)
            np.testing.assert_array_equal(commands, branch(modified, str(magnitude))['tape'])
        assert branch(modified, '0.0') == branch(row, 'receipt_zero')


def verify_practice(data, images, games, bank, speed, archive):
    checked(data)
    limits = np.asarray(data['limits'])
    rows = {(r['m']['i'], r['m']['j']): r for r in data['rows']+data['unchanged']}
    assert len(rows) == 159
    reissued = 0
    for i, g in enumerate(games):
        params = play.make(images, games, i)
        p, = g['points']
        for j, r in enumerate(g['requests'][1:], 1):
            row = rows.pop((i, j))
            m = row['m']
            start = g['requests'][j-1]['recovery']+4
            assert m['f'] == r['choice']['f'] and m['t'] == r['tick'] and m['revision'] == r['revision']
            assert m['won'] == p['placements']['delivered'][j]['near_landed']
            img = images[i]['rows'][j-1]
            assert img['start'] == start and img['label'] == m['f']
            assert m['credit'] == next(k for k in range(start, m['t']) if p['obs'][k][0])
            ref = np.asarray(p['obs'][m['t']][3])
            f = np.asarray(m['f'])
            ordinary = prior.replay(archive, f, m['revision'], ref, limits)
            before = np.asarray(p['actions'][start:m['credit']])[:, :5]
            lead = m['t']-m['credit']
            full = np.vstack((before, np.zeros((lead, 5)), ordinary))

            def check(name, commands):
                if 'index' in row:
                    np.testing.assert_array_equal(commands, branch(row, name)['tape'])
                else:
                    np.testing.assert_array_equal(commands, full)
            check('base', full)
            for label, weights in params[1].items():
                # Enforce the two-read camera delay independently by removing later images.
                x = play.policy.camera_key(img['ball'][:5], img['blade'][:3]+[None]*2, label == 'rgb')
                estimate = play.policy.lens.predict(weights, x) if x is not None else None
                actor = play.policy.Early(ref, limits, params[0], bank, speed, estimate)
                details = row['details'][label]
                if estimate is not None:
                    np.testing.assert_array_equal(estimate, details['lens'])
                assert actor.allowed == details['onset']
                prefix = np.array([actor.write(packet) for packet in img['ball'][m['credit']-start:]])
                active = actor.cue(f)
                assert active == details['active']
                n = min(len(p['obs'])-m['t'], 46, r.get('recovery', m['t']+46)-m['t'])
                update = play.policy.motor.renewed(o[1] for o in p['obs'][m['t']:m['t']+n]) if active else None
                check(label, np.vstack((before, prefix, actor.stroke(f, ordinary, active, update))))
                if label == 'rgb':
                    check('fixed', np.vstack((before, prefix, actor.stroke(f, ordinary, active))))
            reissued += 4
    assert not rows
    return reissued


def practice_stats(data):
    summary = prior.summarize(data, read(play.CUTS))
    all_rows = data['rows']+data['unchanged']
    for mode in ('rgb', 'ball'):
        high = np.array([r['m']['f'][1] > 1.2 for r in all_rows])
        onset = np.array([r['details'][mode]['onset'] for r in all_rows])
        active = np.array([r['details'][mode]['active'] for r in all_rows])
        history = [r for r in data['rows'] if r['details'][mode]['active']]
        summary[mode].update(total=int(onset.sum()), true_high=int(high.sum()), early_high=int((onset & high).sum()),
                             active=int(active.sum()), active_high=int((active & high).sum()), drive=stats(history, mode))
    return summary


def run():
    from scripts.experimental import tt1065_rotary_transfer as body
    assert not REPORT.exists()
    files = [Path(__file__), TRAJECTORIES, SHIFT, play.OUT, net.OUT, Path(prior.__file__)]
    arm = body.Arm()
    shift = np.load(SHIFT)['shift']
    old = read(TRAJECTORIES)
    limits = np.array(old['limits'])
    additional = read(net.OUT)
    checked(additional)
    data = read(play.OUT)
    files += [*data['pins'], *additional['pins']]
    raw = read(play.IMAGES)
    camera, practice = raw['games'], read(play.PRACTICE)['games']
    archive = (*prior.source.bank(), None)
    with np.load(play.BANK) as b:
        bank, speed = (b['keys'], b['codes']), float(b['speed'])
    count = verify_practice(data, camera, practice, bank, speed, archive)
    result = dict(practice=practice_stats(data), reissued=count, checked=data['checks'],
                  diagnostic_checks=additional['checks'], motion_scopes=len(data['rows']),
                  compute=dict(net=additional['cpu'], practice=data['cpu'], bank=json.loads(play.META.read_bytes())['cpu']))
    for panel in (909, 914):
        path = ROOT/f'trial_{panel}.json.gz'
        base = read(path)
        checked(base)
        files += [path, *base['pins']]
        trials = base['rows']
        result['diagnostic_checks'] += base['checks']
        other = [r for r in additional['rows'] if r['m']['panel'] == panel]
        games = practice if panel == 909 else read(prior.source.HISTORY[914])['games']
        verify_diagnostic(panel, games, old['rows'], other, trials, arm, shift, limits)
        result[panel] = dict(attempts(trials), roll={str(a):stats(other, str(a)) for a in net.ANGLES})
        result['compute'][panel] = base['cpu']
    result.update(cpu=cpu(), pins=pins(files))
    REPORT.write_text(json.dumps(result, indent=2)+'\n')
    print(result['compute'], count, result['checked'], result['diagnostic_checks'])
    for name, rec in result['practice'].items():
        print(name, rec['legal'], rec['stable'], rec['gains'], rec['displaced'])


if __name__ == '__main__':
    run()
