"""CL1539. Four-read forecasts on the common prefix of real archived interventions."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import local_drive as model, signed_response as prior, signed_response_archive as archive
from . import signed_response_score as base, signed_response_state_score as split

ROOT = Path('artifacts/cl1539_local_drive')
LOCK = '255b45ea3b0c2c9a0bcef8ca9aa1ca05f4f539a81ca7b68179eefbea9dfa1997'
BLOCK = archive.DATA/'cl629_block_credit'


def load():
    practice, cases, limits, pose, shift, manifest, files = split.reverse_split()
    train, report = BLOCK/'train.json.gz', BLOCK/'results.json'
    files.extend((train, report))
    assert archive.read(report)['pins'][str(train)] == archive.digest(train)
    source = archive.read(train)
    assert source['pins'][str(archive.GAMES)] == archive.digest(archive.GAMES)
    indexes = []
    for stage in source['stages']:
        index = {(r['id'], r['leg']): r for r in stage}
        assert len(index) == len(stage) == 93
        indexes.append(index)
    assert len(indexes) == 3
    trials = []
    for case in sorted(cases, key=lambda c: (c.game, c.leg)):
        key = manifest['test'][case.game], case.leg
        stop = round(case.forecast[2]*60)
        blocks = []
        for depth in (2, 1, 0):
            r = indexes[depth][key]
            assert r['slot'] == case.game % 4
            np.testing.assert_array_equal(r['key'][:6], case.forecast)
            start, end = stop-4*(depth+1), stop-4*depth
            assert start >= prior.ORIGIN and min(r['steps']) > end
            q = np.asarray(r['q'])[:, :end+1]
            u = np.asarray(r['u'])[:, :end]
            assert (abs(u) <= .8).all()
            np.testing.assert_array_equal(u[0], case.rate[0, :end])
            np.testing.assert_array_equal(q[0], case.labels['stock'][0, :end+1])
            assert (q[:, :start+1] == q[0, :start+1]).all() and (u[:, :start] == u[0, :start]).all()
            for i, sign in enumerate((1, -1), 1):
                np.testing.assert_array_equal(u[i, start:], np.clip(
                    u[0, start:]+sign*np.asarray(r['probe']), -.8, .8))
            ref = prior.references(case.ref, u, limits)
            blocks.append((start, ref[:, start+1:], q[:, start:end+1]))
        levels = prior.references(case.ref, case.rate[:1, :stop], limits)[0]
        original = case.labels['stock'][0, :stop+1]
        legal = indexes[0][key]['legal']
        trials.append((case.game, case.leg, case.forecast, original, levels, blocks, legal))
    return practice, trials, limits, pose, shift, manifest, files


def joint_difference(trajectory, stride):
    end = trajectory[:, -1]
    speed = end-trajectory[:, -2]
    return prior.contrasts(np.stack((end-trajectory[:, 0], speed), axis=1)/stride)[2]


def physical(q, k, forecast, pose, shift):
    # Recover absolute clock indices without adding any other observed read.
    path = np.pad(q, ((0, 0), (k, 0), (0, 0)))
    values = prior.measure(path, k+np.array([3, 4]), forecast, pose, shift)
    return prior.contrasts(values).tolist()


def evaluate(player, trials, limits, pose, shift):
    decisions, blocks = [], []
    after_high = False
    updates = 0
    for game, leg, forecast, original, levels, stage, legal in trials:
        player.start()
        current_high = False
        for position, (start, applied, measured) in enumerate(stage):
            prefix = original[:start+1]
            refs = levels[:start+1]
            player.observe(prefix, refs)
            pred = player.predict(prefix, refs, applied)
            lag = float((refs[-1, 1]-prefix[-1, 1])/limits[0, 1])
            current_high |= lag >= 1.
            info = dict(game=game, leg=leg, start=start, lag=lag,
                        after_high=after_high, lead=12-position*4)
            blocks.append(dict(**info,
                               predictions={k: joint_difference(v, limits[0]).tolist()
                                            for k, v in pred.items()},
                               measured=joint_difference(measured, limits[0]).tolist()))
            if position == 2:
                predictions = {k: physical(v, start, forecast, pose, shift) for k, v in pred.items()}
                actual = physical(measured, start, forecast, pose, shift)
                decisions.append(dict(**info, forecasts=predictions, actual=dict(stock=actual),
                                      legal=legal))
        # Only actual unchanged trajectory, strictly before rounded arrival.
        player.observe(original[:-1], levels[:-1])
        updates += player.read-1
        after_high = current_high
    return decisions, blocks, updates


def actions(rows, role, guard):
    moves, delivered, legal, gained, lost, openings = [0]*6
    realized, choices = [], [0]*3
    for row in rows:
        option = model.choose(np.asarray(row['forecasts'][role]))[0 if guard else 1]
        observed = np.asarray(row['actual']['stock'])
        good = model.choose(observed)[2]
        delivered += int(good[option])
        result = row['legal']
        legal += int(result[option])
        gained += int(result[option] and not result[0])
        lost += int(result[0] and not result[option])
        openings += int(row['leg'] == 0 and result[0] and not result[option])
        moves += int(bool(option))
        choices[option] += 1
        realized.append(observed[option-1].mean(0) if option else np.zeros(3))
    motion = base.grouped(np.array([r['game'] for r in rows]), np.stack(realized)).mean(0)
    return dict(changed=moves, choices=choices, delivered=delivered, legal=legal, saves=gained,
                losses=lost, opening_losses=openings, realized_mean=motion.tolist())


def movement(rows):
    if not rows:
        return None
    games = np.array([r['game'] for r in rows])
    actual = np.array([r['measured'] for r in rows])
    errors = {}
    for role in rows[0]['predictions']:
        forecast = np.array([r['predictions'][role] for r in rows])
        errors[role] = base.grouped(games, abs(forecast-actual)).mean(0).tolist()
    return dict(n=len(rows), launches=len(np.unique(games)), joint_mae=errors)


def evaluate_score(decisions, blocks):
    games = np.array([r['game'] for r in decisions])
    truth = np.array([r['actual']['stock'] for r in decisions])
    roles = {}
    for role in decisions[0]['forecasts']:
        pred = np.array([r['forecasts'][role] for r in decisions])
        errors = base.grouped(games, abs(pred-truth).mean(2))
        signs = [base.signs(truth[:, 2, :, j], pred[:, 2, :, j], games, 1e-10) for j in range(2)]
        roles[role] = dict(mae=errors.mean(0).tolist(), odd_by_launch=errors[:, 2].tolist(),
                           sign=signs)
    report = dict(scores=roles, games=np.unique(games).tolist())
    available = [model.choose(np.array(r['actual']['stock']))[2] for r in decisions]
    report['available'] = int(np.any(available, axis=1).sum())
    report['baseline_legal'] = sum(int(r['legal'][0]) for r in decisions)
    for role in roles:
        roles[role]['guarded'] = actions(decisions, role, True)
        roles[role]['fastest'] = actions(decisions, role, False)
    report['subsets'] = {k: movement(v) for k, v in dict(
        all=blocks, high=[b for b in blocks if b['lag'] >= 1.],
        extreme=[b for b in blocks if b['lag'] > 3.46],
        opening=[b for b in blocks if not b['leg']], replies=[b for b in blocks if b['leg']],
        after_high=[b for b in blocks if b['after_high'] and b['lag'] < 1.],
        early=[b for b in blocks if b['lead'] == 12],
        middle=[b for b in blocks if b['lead'] == 8],
        late=[b for b in blocks if b['lead'] == 4]).items()}
    online = roles['online']
    gate = all(r['balanced'] is not None and r['balanced'] > .5 for r in online['sign'])
    report['comparisons'] = {}
    for name in ('diagonal', 'frozen'):
        other = np.array(roles[name]['odd_by_launch'])
        improvement = other-online['odd_by_launch']
        relative = improvement.mean(0)/np.maximum(other.mean(0), 1e-15)
        worst = (improvement.sum(0)-improvement.max(0))/(len(other)-1)
        report['comparisons'][name] = dict(relative=relative.tolist(), without_best=worst.tolist(),
                                            better=(improvement > 0).sum(0).tolist())
        gate = gate and min(relative[:2]) >= .10 and min(worst[:2]) > 0.
    high = report['subsets']['high']['joint_mae']
    choice = online['guarded']
    gate = (gate and np.mean(high['online'][1]) < np.mean(high['frozen'][1])
            and choice['delivered'] >= roles['frozen']['guarded']['delivered']+2
            and choice['saves'] >= choice['losses'])
    report['passes'] = bool(gate)
    return report


def run():
    start = process_time()
    protocol = ROOT/'PROTOCOL.md'
    assert archive.digest(protocol) == LOCK
    practice, trials, limits, pose, shift, manifest, files = load()
    table, diagonal, count = model.acquire(practice, limits)
    player = model.Player(table, diagonal)
    rows, blocks, writes = evaluate(player, trials, limits, pose, shift)
    summary = evaluate_score(rows, blocks)
    files.extend([protocol, Path(__file__), *[Path(m.__file__)
                  for m in (model, archive, prior, base, split)]])
    pins = {str(f.resolve().relative_to(Path.cwd())): archive.digest(f) for f in files}
    data = dict(manifest=manifest, training_intervals=count, updates=writes, summary=summary,
                rows=rows, blocks=blocks, pins=pins, cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(data, separators=(',', ':'), allow_nan=False)+'\n')
    print(count, writes, summary['available'], summary['baseline_legal'], summary['passes'])
    for role, r in summary['scores'].items():
        print(role, r['mae'][2], [v['balanced'] for v in r['sign']], r['guarded'], r['fastest'])
    print('cpu', data['cpu'])


if __name__ == '__main__':
    run()
