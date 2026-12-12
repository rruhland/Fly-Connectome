"""Learn one two-phase arm reflex from matched binary practice rewards."""
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import tt1020_referee_cache as cache, tt1105_replay_physics as referee
from . import tt1211_pitch_mentor as motor, tt1251_mixed_pressure as mixed
from .tt4_transfer_trial import _read, _write, _hash

R = motor.R
T, O, S = R.T, R.O, R.S
ROOT = Path('artifacts/tt1270_two_phase')
PLAN = ROOT / 'protocol.json'
SCORES = ROOT / 'practice.json.gz'
POLICIES = ROOT / 'policies.json'
PANELS = {1189: R.B, 1251: mixed}
DOSES = (.8, 1., 1.2)


def enabled(pre):
    return any(R.trigger(p['x'], .32) for p in pre)


def bank():
    """Drive shoulder, elbow and wrist together, then reverse. Base and roll stay free."""
    rng = np.random.default_rng(12701212)
    direction = rng.uniform(-.65, .65, (48, 3))
    turn = rng.choice([4, 6, 8], len(direction))
    ratio = rng.choice([.4, 1., 2.5], len(direction))
    phase = np.where(np.arange(14) < turn[:, None], 1., -ratio[:, None])
    phase /= np.maximum(1., ratio[:, None])
    shape = phase[:, :, None] * direction[:, None, :]
    return np.concatenate((shape, -shape))


def decide(lessons, excluded):
    """Use only the binary awards on other launches, selecting one pulse offline."""
    examples = [v for v in lessons if v['launch'] != excluded]
    paid = np.array([r['paid'] for r in examples], bool)
    y = np.array([r['awards'] for r in examples], bool)
    safe = y[paid].all(axis=(0, 2))
    scores = y[~paid].sum(axis=0)
    eligible = np.flatnonzero(safe & (scores[:, 1] >= 2))
    if len(eligible) == 0:
        return None
    size = np.linalg.norm(bank(), axis=(1, 2))
    idx = max(eligible, key=lambda i: (scores[i].sum(), scores[i].min(), -size[i]))
    return dict(index=int(idx), saved=scores[idx].tolist(), paid=int(paid.sum()),
                pulse=bank()[idx].tolist())


class Select(T.Select):
    """At deployment the only new parameters are one 14-by-3 drive table."""
    def __init__(self, m, mem, pulse):
        super().__init__(m, mem)
        self.pulse = np.asarray(pulse) if enabled(m.pre) else None

    def step(self, j, x, q, prev, ref, limits):
        u = super().step(j, x, q, prev, ref, limits)
        if self.pulse is None or j >= len(self.pulse):
            return u
        raw = motor.raw(self, j)
        if raw is None or not len(raw):
            return u
        drive = raw[0].copy()
        drive[1:4] += self.pulse[j]
        return self.m.actor.act('optical', drive, q, prev, ref, limits)


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    files = [Path(m.__file__) for m in (cache, referee, referee.J, referee.C, motor, R, T, O)]
    files += [Path(__file__), referee.C.L.F.CPP]
    rows = []
    for panel, module in PANELS.items():
        report = module.ROOT / 'prior.json'
        files += [module.PLAN, report, Path(module.S.__file__)]
        for i, h in enumerate(_read(report)['files']):
            path = module.ROOT / f'prior-{i:02}.json.gz'
            files.append(path)
            assert _hash(path) == h
            for j, pt in enumerate(_read(path)['points']):
                for k, w in enumerate(pt['windows']):
                    if not k:
                        continue
                    rows.append(dict(panel=panel, origin=str(path), point=j, leg=k,
                                     launch=pt['card']['id'], active=enabled(w['pre']),
                                     paid=pt['credit'][k]['legal']))
    assert len(rows) == 55 and sum(r['active'] for r in rows) == 19
    pins = {str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files}
    _write(PLAN, dict(pins=pins, rows=rows, doses=DOSES,
        method='TT1210 public rapid cue. On the eleven active TT1189 strokes, practice '
        '96 shared two-phase perturbations to shoulder, elbow and wrist at three '
        'amplitudes. Use the TT1105 training referee on reconstructed public drives. '
        'Refresh encoder feedback but hold the original optical drive in practice. '
        'Require unedited awards to match. For each held launch remove all of its '
        'practice outcomes. Retain pulses protecting every remaining prior win '
        'at all amplitudes and rescuing at least two misses at unit amplitude. '
        'Maximize total rescues, then worst dose, then minimize drive norm. '
        'Native test each activated stroke with original public prefix and memory, '
        'fresh camera, encoder feedback and readout, plus sign reversal. Native '
        'reissue of all signed commands. Reuse unchanged decisions when inactive. '
        'Historical isolated strokes only. Labels and cue incidence already seen.',
        gate='Require >=2 additional TT1189 wins, zero spoils and more wins than '
        'sign reversal for native TT1251 transfer. On TT1251 require >=2 additional '
        'wins, no spoils and more wins than reversal. Keep launch exclusion on '
        'both panels. Stop for insufficient evidence on failure.'))


def check():
    cfg = _read(PLAN)
    assert all(_hash(Path(f)) == h for f, h in cfg['pins'].items())
    return cfg['rows']


def history(row):
    game = _read(Path(row['origin']))
    j, k = row['point'], row['leg']
    pt = game['points'][j]
    w = pt['windows'][k]
    mem = T.Memory('carry', game['start'])
    for n, point in enumerate(game['points'][:j+1]):
        for entry in point['credit'][:k if n == j else None]:
            mem.update(entry['eligibility'], entry['legal'])
    assert R.digest_json(mem.state()) == w['memory']
    return pt, w, mem


def reconstruct(m, pt, w, mem):
    m.pre = w['pre']
    movement = T.Select(m, mem)
    h, prev = w['ticks'], np.array(w['pre'][-1]['q'])
    gain = m.actor.gain
    args = (gain, np.array(h[0]['q']), prev, np.array(h[0]['ref']), m.limits[0])
    tape = pt['actions'][w['t']:]
    drive = referee.J.direct(gain, w['pre'][-1], h, tape)
    for j, v in enumerate(h[:20]):
        q, ref = np.array(v['q']), np.array(v['ref'])
        u = movement.step(j, v['x'], q, prev, ref, m.limits)
        assert u.tolist() == tape[j]
        d = motor.raw(movement, j)
        if j < 14:
            assert d is not None and len(d)
        if d is not None and len(d):
            drive[j] = d[0]
            np.testing.assert_array_equal(m.actor.act('optical', d[0], q, prev, ref, m.limits), u)
        prev = q
    return args, drive


def practice():
    rows = check()
    start = process_time()
    S.C.worker([1])
    arena = S.M.WORLD[0][0]
    arena.max_steps = 1000000
    m = T.motor('prior')
    env = cache._env(arena)
    changes = (bank()[:, None] * np.array(DOSES)[None, :, None, None]).reshape(-1, 14, 3)
    lessons = []
    for i, r in enumerate(rows):
        if r['panel'] != 1189 or not r['active']:
            continue
        path = ROOT / f'practice-{i:02}.json.gz'
        if not path.exists():
            t = process_time()
            pt, w, mem = history(r)
            with T.course(arena), R.B.S.enabled(arena), S.C.NEAR.local.partner.enabled([]):
                cache._replay(arena, pt, 0, w['t'], O.advance)
                args, drive = reconstruct(m, pt, w, mem)
                np.testing.assert_array_equal(arena.joints, args[1])
                batch = np.repeat(drive[None], 1 + len(changes), axis=0)
                batch[1:, :14, 1:4] += changes
                with referee.referee(referee.table_contact(pt['events'], w['t'])):
                    awards = referee.C.teacher(env, batch, args)[0]
                assert awards[0] == r['paid']
                values = awards[1:].reshape(-1, len(DOSES)).tolist()
                _write(path, dict(i=i, launch=r['launch'], paid=r['paid'], awards=values,
                                  cpu=process_time()-t, protocol=_hash(PLAN)))
        v = _read(path)
        assert v['protocol'] == _hash(PLAN) and v['i'] == i
        lessons.append(v)
        print(i, r['paid'], int(np.sum(v['awards'])), round(process_time()-start, 2), flush=True)
    _write(SCORES, dict(protocol=_hash(PLAN), files={str(v['i']): _hash(
        ROOT / f"practice-{v['i']:02}.json.gz") for v in lessons}, cpu=process_time()-start))
    policies = {str(r['launch']): decide(lessons, r['launch']) for r in rows if r['active']}
    _write(POLICIES, dict(protocol=_hash(PLAN), scores=_hash(SCORES), policies=policies))
    print({key: val and (val['index'], val['saved']) for key, val in policies.items()})


if __name__ == '__main__':
    for action in sys.argv[1:]:
        globals()[action]()
