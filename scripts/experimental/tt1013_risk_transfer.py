"""Predict the need for a movement correction using only outcomes of attempted actions."""
from pathlib import Path
import sys

import numpy as np

from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path('artifacts/tt1013_risk_transfer')
PLAN = ROOT / 'protocol.json'
TRAIN = Path('artifacts/tt1000_velocity_practice')
TEST = Path('artifacts/tt1001_exit_reflex')
SUPPORT = Path('artifacts/tt988_public_support')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__).resolve().relative_to(Path.cwd()), TRAIN/'protocol.json',
             TRAIN/'summary.json', TEST/'protocol.json', SUPPORT/'summary.json']
    _write(PLAN, dict(
        pins={str(f): _hash(f) for f in files},
        method='Training on TT1000/957. Two ridge readouts predict the fault '
        'rate of the original and mean of ten nonzero interventions from '
        'optical familiarity and the public estimated strike of the original '
        'drive. No intervention results or contact sensors in the features. '
        'Use the TT1001 learned edit only if offered and the estimated '
        'fault rate falls. Update only the action actually taken with its '
        'one binary outcome. No matched outcomes revealed to the learner on '
        'TT969. The new action is a different corrective policy so the '
        'estimated fault rate of other actions is a prior only. '
        'Test on all TT1001 eligible rows with original agreement. Compare '
        'with keep, edit whenever offered, edit if outside TT988 support, '
        'empty, frozen, carry online rewards alone and errors alone. '
        'TT969 history known but TT1001 outcomes not read. No rollout credit.',
        decision='For live transfer require >=4 net rescues with <=1 lost '
        'win, no lost opening and higher net than editing whenever offered. '
        'For continued acquisition also beat frozen, cold and outcome '
        'ablations. No tuning on these data.'))


def feature(packet, relative_distance):
    x, z = np.asarray(packet['x']), np.asarray(packet['z'])
    t = z[0]
    pos = x[:3] + t*x[3:] - [0., 0., 4.905*t*t]
    vx, vy, vz = z[18:21]
    time = (vz + np.sqrt(max(.01, vz*vz + 19.62*(pos[2]-.78)))) / 9.81
    dx, dy = pos[:2] + time*np.array([vx, vy]) / (1 + .08*max(0., vy)*time)
    gap = np.linalg.norm(packet['rel'])
    at_net = -pos[1] / max(vy, .5)
    clearance = pos[2] + vz*at_net - 4.905*at_net**2 - .94
    return np.clip([1., relative_distance-1., (gap-.06)/.025, (abs(dx)-.45)/.30,
                    (.2-dy)/.4, (dy-1.2)/.4, -clearance/.2, (abs(pos[0])-.25)/.15,
                    (1.02-pos[2])/.1, (pos[2]-1.22)/.1, (vz-vy)/1.5], 0., 3.)


class Risk:
    def __init__(self):
        self.mass = np.stack([np.diag([1.] + [4.]*10)]*2)
        self.labels = np.zeros((2, 11))

    def observe(self, x, action, fault):
        self.mass[action] += np.outer(x, x)
        self.labels[action] += x*float(fault)

    def choose(self, x, offered):
        if not offered:
            return False
        prior, edit = (x @ np.linalg.solve(m, y) for m,y in zip(self.mass, self.labels))
        return bool(prior > edit)


def archives(folder, role):
    p = _read(folder/'protocol.json')
    s = _read(folder/'summary.json')
    assert s['protocol'] == _hash(folder/'protocol.json')
    support = _read(SUPPORT/'summary.json')
    optical = SUPPORT/'observations.json.gz'
    assert _hash(optical) == support['readings']
    cutoff = support['report']['6-6']['standard']['cutoff']
    index = {(r['launch'], r['leg']): r for r in _read(optical)[role]}
    rows = []
    for i,(game,h) in enumerate(zip(p['games'], s['files'], strict=True)):
        f = folder/f'game-{i:02}.json.gz'
        assert _hash(f) == h and _hash(Path(game)) == p['pins'][game]
        g = _read(f)
        assert g['protocol'] == s['protocol']
        points = _read(Path(game))['points']
        for row in g['rows']:
            pt = points[row['j']]
            key = (pt['card']['id'], row['k'])
            obs = index[key]
            assert obs['paid'] == row['paid'] == pt['credit'][row['k']]['legal']
            if row['paid'] != row['legal'][0]:
                continue
            x = feature(row['packet'], obs['6-6']/cutoff)
            offered = bool(np.any(row['coeff'][1]))
            rows.append((key, x, offered, row['opening'], np.asarray(row['legal'], int)))
    return rows


def stream(train, test, mode):
    p = Risk()
    if mode != 'cold':
        for _, x, _, _, y in train:
            p.observe(x, 0, 1-y[0])
            p.observe(x, 1, 1-y[1:].mean())
    trials = []
    for key, x, offered, opening, y in test:
        a = p.choose(x, offered)
        if mode in ('always', 'keep', 'unusual'):
            a = offered and (mode == 'always' or (mode == 'unusual' and x[1] > 0))
        action = int(a)
        paid = int(y[action])
        if mode in ('carry', 'cold', 'wins' if paid else 'errors'):
            p.observe(x, action, 1-paid)
        trials.append(dict(key=key, action=action, paid=paid, opening=opening, base=int(y[0])))
    saved = sum(z['paid'] > z['base'] for z in trials)
    lost = sum(z['paid'] < z['base'] for z in trials)
    return dict(used=sum(z['action'] for z in trials), saved=saved, lost=lost, net=saved-lost,
                opening=sum(z['opening'] and z['paid'] < z['base'] for z in trials)), trials


def run():
    assert all(_hash(Path(f)) == h for f,h in _read(PLAN)['pins'].items())
    train, test = archives(TRAIN, 'practice'), archives(TEST, 'mixed')
    assert not {r[0][0] for r in train}.intersection(r[0][0] for r in test)
    stats, paths = {}, {}
    for mode in ('keep', 'always', 'unusual', 'carry', 'frozen', 'cold', 'wins', 'errors'):
        stats[mode], paths[mode] = stream(train, test, mode)
    a = stats['carry']
    live = a['net'] >= 4 and a['lost'] <= 1 and not a['opening'] and a['net'] > stats['always']['net']
    online = live and all(a['net'] > stats[k]['net'] for k in ('frozen', 'cold', 'wins', 'errors'))
    print(len(train), len(test), stats)
    _write(ROOT/'summary.json', dict(protocol=_hash(PLAN), test=_hash(TEST/'summary.json'),
           train=len(train), eligible=len(test), stats=stats, paths=paths, live=live, online=online))


if __name__ == '__main__':
    {'design': design, 'run': run}[sys.argv[1]]()
