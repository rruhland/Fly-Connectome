"""CL1526. Match the development archives, then expose only public trajectories."""
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import signed_response as model

DATA = Path('artifacts')
PRACTICE = DATA/'cl632_braking_credit'
TRANSFER = DATA/'cl880_racket_drive'
GAMES = DATA/'cl486_live_revision/online/live-0.json.gz'
BANK = DATA/'cl242_recall_games/motor.npz'
SHIFT = DATA/'cl159_signed_gap/observations.npz'
SPLIT = 12


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == '.gz' else raw)


def check_launches(games):
    """Manifest-only audit. Never return launch parameters to the prediction code."""
    unique = []
    for game in games:
        point, = game['points']
        card, shot = point['card'], point['shot']
        assert card['id'] == shot['id'] and game['complete']
        physical = tuple(shot[p+a] for p in ('pos_', 'vel_', 'w_vel_') for a in 'xyz')
        first = game['requests'][0]['choice']['f']
        unique.append((card['id'], card['seed'], card['reply_seed'], physical, tuple(first)))
    for field in zip(*unique, strict=True):
        if len(set(field)) != len(games):
            raise ValueError('Launch repeated')
    return [r[0] for r in unique]


def prefix_check(q, rates, steps, start):
    """No reads through the first differing command may differ."""
    assert np.isfinite(q).all() and np.isfinite(rates).all()
    assert (np.abs(rates) <= .8).all()
    assert min(steps) > model.ORIGIN and max(steps) <= min(len(q[0]), len(rates[0]))
    for x, u, n in zip(q, rates, steps, strict=True):
        length = min(n, steps[0])
        changed = np.flatnonzero((u[:length] != rates[0, :length]).any(axis=1))
        first = changed[0] if len(changed) else length
        if first < model.ORIGIN:
            raise ValueError('Tape depends on a later optical read')
        stop = min(length, first+1)
        if not np.array_equal(x[:stop], q[0, :stop]) or not np.array_equal(x[0], start):
            raise ValueError('Branches lack shared encoder prefix')


def verify_cue(game, r, v, limits):
    point, = game['points']
    request = game['requests'][r['leg']]
    tick, choice = request['tick'], request['choice']
    assert all(r[k] == v[k] for k in ('id', 'game', 'slot', 'leg', 'key'))
    assert r['id'] == point['card']['id']
    assert r['key'] == [*choice['f'], choice['key']] and request['clock'] == r['key'][2]*60
    assert request['clock'] > model.ORIGIN+2
    u = np.asarray(r['u'])
    q = np.asarray(r['q'])
    tape = np.asarray(v['commands'])
    ref = np.array(point['obs'][tick][3])
    start = point['obs'][tick][2]
    assert len(u) == len(q) == 21 and len(tape) == 3
    prefix_check(q, u, r['steps'], start)
    valid = r['steps'][0]
    np.testing.assert_array_equal(tape[0, :valid], u[0, :valid])
    for mode in ('stock', 'medium'):
        levels = np.asarray(v[mode]['q'])
        prefix_check(levels, tape, v[mode]['steps'], start)
        np.testing.assert_array_equal(levels[0, :model.ORIGIN+1], q[0, :model.ORIGIN+1])
        if mode == 'stock':
            assert v[mode]['steps'][0] == valid
            np.testing.assert_array_equal(levels[0, :valid], q[0, :valid])
    # Compare the recorded actual rolling player's order and integration
    # only until its transition to a recovery command or termination.
    n = min(valid, len(point['actions'])-tick, len(point['obs'])-tick-1,
            request.get('recovery', tick+valid)-tick)
    assert n > model.ORIGIN
    source = np.array([x[2:] for x in point['obs'][tick:tick+n+1]])
    commands = np.array(point['actions'][tick:tick+n])[:, :5]
    np.testing.assert_array_equal(commands, tape[0, :n])
    check = model.references(ref, tape[:1, :n], limits)[0]
    np.testing.assert_allclose(check, source[:, 1], atol=1e-12, rtol=0.)
    np.testing.assert_allclose(q[0, :n], source[:-1, 0], atol=1e-12, rtol=0.)
    return ref, n


@dataclass
class Practice:
    ref: np.ndarray
    rate: np.ndarray
    q: np.ndarray
    steps: list
    arrival: float


@dataclass
class TestCue:
    game: int
    leg: int
    ref: np.ndarray
    rate: np.ndarray
    prefix: np.ndarray
    forecast: np.ndarray
    # Evaluation only.
    labels: dict
    steps: dict


def load():
    summaries = [PRACTICE/'support.json', TRANSFER/'results.json']
    sources = [GAMES, BANK, SHIFT, *summaries]
    practice, test = [], []
    checked = 0
    games = read(GAMES)['games']
    assert len(games) == 24
    ids = check_launches(games)
    with np.load(BANK) as data:
        limits = data['limits'][:, :5]
    with np.load(SHIFT) as data:
        shift = data['shift']
    from scripts.experimental import tt1065_rotary_transfer as body
    sources.extend((body.MODEL, Path(body.__file__)))
    a, b = [read(path)['pins'] for path in summaries]
    assert a[str(BANK)] == digest(BANK) and b[str(SHIFT)] == digest(SHIFT)
    assert b[str(body.MODEL)] == digest(body.MODEL)
    for slot in range(4):
        paths = (PRACTICE/f'training-{slot}.json.gz', TRANSFER/f'case-{slot}.json.gz')
        sources.extend(paths)
        archives = []
        for path, pins in zip(paths, (a, b), strict=True):
            assert pins[str(path)] == digest(path)
            part = read(path)
            assert part['pins'][str(GAMES)] == pins[str(GAMES)] == digest(GAMES)
            archives.append(part['rows'])
        expected = [(i, j) for i in range(slot, 24, 4)
                    for j in range(len(games[i]['requests']))]
        for (i, j), r, v in zip(expected, *archives, strict=True):
            assert (r['slot'], r['game'], r['leg']) == (slot, i, j)
            ref, n = verify_cue(games[i], r, v, limits)
            checked += n
            if i < SPLIT:
                practice.append(Practice(ref, np.array(r['u']), np.array(r['q']),
                                         r['steps'], r['key'][2]*60))
            else:
                modes = ('stock', 'medium')
                prefix = np.array(v['stock']['q'][0][:model.ORIGIN+1])
                test.append(TestCue(i, j, ref, np.array(v['commands']), prefix,
                                    np.array(v['key'][:6]),
                                    {m: np.array(v[m]['q']) for m in modes},
                                    {m: v[m]['steps'] for m in modes}))
    assert len(practice)+len(test) == 93
    audit = dict(practice_launches=ids[:SPLIT], test_launches=ids[SPLIT:],
                 practice_cues=len(practice), test_cues=len(test),
                 verified_rolling_steps=checked)
    return practice, test, limits, body.Arm().pose, shift, audit, sources


def train(practice, limits):
    rng = np.random.default_rng(1526)
    x, y, controls, centers, center_y, fast = [], [], [], [], [], []
    clipped = truncated = 0
    for case in practice:
        # k < arrival, so there are ceil(arrival) eligible reads starting at 0.
        count = min(min(case.steps), int(np.ceil(case.arrival)))
        truncated += int(min(case.steps) < int(np.ceil(case.arrival)))
        keep = slice(model.ORIGIN, count-1)
        rates = case.rate[:, :count-1]
        du = np.diff(model.references(case.ref, rates, limits), axis=1)
        clipped += int(np.sum(abs(du-rates*limits[0]) > 1e-12))
        dy = np.diff(case.q[:, :count], axis=1)
        centers.append(model.design(du[:1], dy[:1])[0, keep])
        center_y.append(dy[0, keep])
        du, dy = du[1:]-du[:1], dy[1:]-dy[:1]
        rows = model.design(du, dy)[:, keep]
        # Break only the command association, retaining the same past outputs.
        altered = rows.copy()
        altered[:, :, 0] = rows[rng.permutation(len(rows)), :, 0]
        x.append(rows.reshape(-1, 2, model.JOINTS, model.LAGS))
        controls.append(altered.reshape(x[-1].shape))
        y.append(dy[:, keep].reshape(-1, model.JOINTS))
        v = model.HZ*np.linalg.norm(np.diff(case.q[0, :count-1], axis=0), axis=1)
        fast.append(np.tile(v[model.ORIGIN-1:] >= 2., len(rows)))
    x, y = np.concatenate(x), np.concatenate(y)
    support = dict(all=model.excitation(x), fast=model.excitation(x[np.concatenate(fast)]),
                   center_rows=sum(map(len, centers)), clipped_joint_steps=clipped,
                   truncated=truncated)
    center = model.fit(np.concatenate(centers), np.concatenate(center_y),
                       coupled=False, feedback=False)
    fits = dict(full=model.fit(x, y),
                diagonal=model.fit(x, y, coupled=False, feedback=False),
                duplicate=model.fit(x, y, coupled=False),
                commands=model.fit(x, y, feedback=False),
                shuffled=model.fit(np.concatenate(controls), y))
    fits['zero'] = np.zeros_like(fits['full'])
    return center, fits, support
