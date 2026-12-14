"""Historical native experiments. Simulation labels are invisible to the player."""
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
from time import process_time
import json
import sys

import numpy as np

from . import early_recovery as source

ROOT = Path('artifacts/cl010_coordinated')


@lru_cache(maxsize=2)
def observed(latch):
    from scripts.experimental import tt1432_long_cut as long, tt2160_deep_contact as deep
    assert deep.V.C.B is long.C.B
    # Compose TT2160's pre-contact recorder with the actual 40-command
    # instructor. TT1432 alone handles both states of the table latch.
    with patch.object(deep, 'COMPILE', lambda _: long.compiled.__wrapped__(latch)):
        return deep.instrument.__wrapped__(True)


def measure(long, arena, sim, cut, latch, tapes):
    trace = np.full((len(tapes), 120, 17), np.nan)
    original = sim.trajectories
    operator = observed(latch)
    with (patch.object(sim, 'trajectories', lambda *a, **kw: original(*a, traces=trace, **kw)),
          patch.object(long, 'compiled', lambda _: operator)):
        result = long.measure(arena, sim, cut, latch, tapes)
    return dict(legal=result['legal'].astype(bool), approach=result['approach'],
                motion=trace[:, 0, :15].copy(), departure=result['exit'])


def probes(tape, row, i):
    return source.interventions(tape, row['cue_lead'])[PROBES]


PROBES = [0] + [j for j in range(1, 61) if j % 4 in (1, 0)]


def capture(slot, make=None, parts=1):
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as train
    from scripts.experimental.tt4_transfer_trial import _read

    rows, legal, paired, _ = source.load()
    a, motor, sim = train.L.setup(slot)
    a.max_steps = 1000000
    data = []
    p = long.P
    with (np.load(source.ROOT/'records.npz') as f, p.T.course(a), train.X.Z.enabled(a),
          p.S.C.NEAR.local.partner.enabled([])):
        state, received, latch = f['state'], f['received'], f['latch']
        ref, departures = f['approach'][:, 0], f['departure'][:, 0]
        for i in range(slot, len(rows), parts):
            if make is nearest and i < 25:
                continue
            r = rows[i]
            pt = _read(Path(r['file']))['points'][r['point']]
            w = pt['windows'][r['leg']]
            cut = p.cache._Cut(state[i], received[i], train.D.args(w, motor, -8))
            begin = w['t']-8
            tape = np.pad(np.array(pt['actions'][begin:begin+40])[:, :5], ((0, r['padded']), (0, 0)))
            tapes = tape[None] if make is None else make(tape, r, i)
            np.testing.assert_array_equal(tapes[0], tape)
            def run(c, u):
                return measure(long, a, sim, c, bool(latch[i]), u)
            record = run(cut, tapes)
            if make in (coordinated, nearest):
                record['effort'] = np.linalg.norm(tapes-tape, axis=(1, 2))
            assert record['legal'][0] == legal[i, 0]
            np.testing.assert_allclose(record['approach'][0], ref[i], rtol=0, atol=1e-8)
            np.testing.assert_allclose(record['departure'][0], departures[i], rtol=0, atol=1e-8)
            if make is probes:
                np.testing.assert_array_equal(record['legal'], legal[i, PROBES])
                for key in ('approach', 'departure'):
                    np.testing.assert_allclose(record[key], f[key][i, PROBES], rtol=0, atol=1e-8)
            elif make is not None:
                win = record['legal']
                record['shifts'] = np.zeros((2, len(tapes)), bool)
                if win.any():
                    for j, dz in enumerate((-.001, .001)):
                        alt = train.A.shifted(a, cut, dz)
                        record['shifts'][j, win] = run(alt, tapes[win])['legal']
                    assert record['shifts'][:, 0].all() == paired[i, 0]
            data.append(dict(i=i, **record))
            if len(data) % 5 == 0:
                print(i, process_time()-start, flush=True)
    name = 'baseline' if make is None else f'{make.__name__}-{slot}'
    path = ROOT/f'{name}.npz'
    np.savez_compressed(path, **{k: np.stack([d[k] for d in data]) for k in data[0]})
    print(path, process_time()-start, flush=True)


def combine(name):
    parts = []
    for j in range(1 if name == 'nearest' else 4):
        with np.load(ROOT/f'{name}-{j}.npz') as data:
            parts.append(dict(data))
    order = np.argsort(np.concatenate([p['i'] for p in parts]))
    result = {k: np.concatenate([p[k] for p in parts])[order] for k in parts[0]}
    np.testing.assert_array_equal(result['i'], np.arange(25 if name == 'nearest' else 0, 61))
    return result


def contact(records):
    a, m = records['approach'], records['motion']
    n = a[..., 7:10] * np.sign(a[..., 8:9])
    np.testing.assert_allclose(np.linalg.norm(n, axis=-1), 1., atol=1e-8)
    gap = m[..., :3] - a[..., 4:7]
    h = (gap*n).sum(-1)
    tangent = gap - h[..., None]*n
    speed = (m[..., 6:9]*n).sum(-1)
    features = np.concatenate([tangent, np.stack([h, n[..., 0], n[..., 2], speed], -1)], -1)
    assert np.isfinite(features).all()
    return features


SCALE = np.array([.03, .03, .03, .02, .12, .12, .6])
GAINS = (.5, 1., 1.5, 2.)
FAMILIES = ('center', 'drive', 'both')


def inverse(effects):
    assert effects.shape == (31, 7)
    x = effects[0]
    jac = ((effects[2::2]-effects[1::2]) / (2*SCALE)).T
    errors = np.zeros((3, 7))
    errors[0, :3] = -x[:3]
    errors[0, 3] = .023 - x[3]
    errors[1, 5:] = min(0., .4-x[5]), max(0., 1.4-x[6])
    errors[2] = errors[0] + errors[1]
    u = (errors/SCALE) @ np.linalg.solve(jac @ jac.T + .25*np.eye(7), jac)
    return np.clip(.42 * u[:, None, :] * np.array(GAINS)[None, :, None], -.8, .8).reshape(12, 3, 5)


def corrections(records):
    all_moves = []
    for i, effects in enumerate(contact(records)):
        u = inverse(effects)
        perm = np.random.default_rng(1014+i).permutation(5)
        all_moves.append(np.concatenate([np.zeros((1, 3, 5)), u, u[:, :, perm]]))
    return np.array(all_moves)


@lru_cache(maxsize=1)
def practice():
    return corrections(combine('probes'))


def apply(tape, lead, adjustments):
    tapes = np.broadcast_to(tape, (len(adjustments), 40, 5)).copy()
    assert 3 <= lead <= 8
    for j, start in enumerate((8-lead, 8, 14)):
        tapes[:, start:start+3] += adjustments[:, j:j+1]
    return np.clip(tapes, -.8, .8)


def coordinated(tape, row, i):
    return apply(tape, row['cue_lead'], practice()[i])


def paired(records):
    return records['legal'] & records['shifts'].all(axis=1)


def remember(camera, commands, wins):
    assert camera.shape == (61, 10) and commands.shape == (25, 13, 3, 5) and wins.shape == (25, 13)
    effort = (commands**2).sum((2, 3))
    chosen = np.where(wins, effort, np.inf).argmin(axis=1)
    scale = np.maximum(camera[:25].std(axis=0), 1e-8)
    distances = ((camera[25:, None]-camera[None, :25])/scale)**2
    nn = distances.sum(-1).argmin(axis=1)
    return nn, chosen, commands[nn, chosen[nn]]


@lru_cache(maxsize=1)
def transfer():
    from . import early_warning
    examples = early_warning.load()[1][-61:]
    for e, r in zip(examples, source.load()[0], strict=True):
        assert (e.panel, e.launch, e.leg, e.lead) == tuple(r[k] for k in ('panel','launch','leg','cue_lead'))
    return remember(np.array([e.early[0] for e in examples]), practice()[:25, :13],
                    paired(combine('coordinated'))[:25, :13])


def nearest(tape, row, i):
    assert i >= 25
    delta = transfer()[2][i-25]
    return apply(tape, row['cue_lead'], np.stack([np.zeros_like(delta), delta]))


def overview(records):
    effects = contact(records)
    r = np.linalg.norm(effects[..., :3], axis=-1)
    hit = records['approach'][..., 18].astype(bool)
    face = hit & (r <= .076) & (effects[..., 3] > 0)
    rim = hit & (r > .076)
    return r, hit, face, rim, effects[..., 6]


def summarize(records, old_saves):
    legal, stable = records['legal'], paired(records)
    r, hit, face, rim, speed = overview(records)
    old = legal[:, 0]
    summary = {}
    for j, label in enumerate(('wins', 'losses')):
        mask = old if not j else ~old
        summary[label] = dict(total=int(mask.sum()), face=int(face[mask, 0].sum()),
                              rim=int(rim[mask, 0].sum()), miss=int((~hit[mask, 0]).sum()))
    for start, label in ((1, 'inverse'), (13, 'shuffled')):
        groups = {}
        for group, name in enumerate((*FAMILIES, 'union')):
            ix = slice(start + 4*group, start + 4*(group+1)) if group < 3 else slice(start, start+12)
            rescues = ~old & stable[:, ix].any(axis=1)
            both = hit[:, :1] & hit[:, ix]
            def difference(metric):
                paired_change = (metric[:, ix]-metric[:, :1])[both]
                return float(np.median(paired_change)) if len(paired_change) else None
            groups[name] = dict(nominal=int((~old & legal[:, ix].any(axis=1)).sum()),
                                paired=int(rescues.sum()), added=int((rescues & ~old_saves).sum()),
                                paired_face=int((~old & (stable[:, ix] & face[:, ix]).any(axis=1)).sum()),
                                retained_contacts=int(both.sum()), median_radius_delta_m=difference(r),
                                median_speed_delta=difference(speed),
                                mean_effort=float(records['effort'][:, ix].mean()))
        summary[label] = groups
    return summary


def panel_data(records, ix):
    return {k: v[ix] for k, v in records.items()}


def report():
    rows, legal, old_stable, _ = source.load()
    probes_data = combine('probes')
    np.testing.assert_array_equal(probes_data['legal'], legal[:, PROBES])
    with np.load(ROOT/'baseline.npz') as baseline:
        for k in ('approach', 'motion', 'departure', 'legal'):
            np.testing.assert_allclose(baseline[k], probes_data[k][:, :1], atol=1e-8, rtol=0)
    records = combine('coordinated')
    reused = combine('nearest')
    np.testing.assert_array_equal(records['legal'][:, 0], legal[:, 0])
    np.testing.assert_array_equal(paired(records)[:, 0], old_stable[:, 0])
    np.testing.assert_array_equal(reused['shifts'][:, :, 0], records['shifts'][25:, :, 0])
    for key in ('motion', 'departure', 'approach', 'legal'):
        np.testing.assert_allclose(reused[key][:, 0], records[key][25:, 0], atol=1e-8, rtol=0)
    splits = dict(tt2260=slice(0, 25), tt2280=slice(25, 43), tt2290=slice(43, 61), later=slice(25, 61))
    best = source.fixed(records['legal'][:25], paired(records)[:25], range(13))
    summaries = {}
    def scores(block, j):
        return dict(nominal=source.compare(block['legal'], j), paired=source.compare(paired(block), j))
    for name, index in splits.items():
        block = panel_data(records, index)
        stats = summarize(block, old_stable[index, 1:].any(axis=1))
        stats['fixed'] = [scores(block, j) for j in range(25)]
        stats['development_choice'] = stats['fixed'][best]
        if name != 'tt2260':
            stats['nearest'] = scores(panel_data(reused, slice(index.start-25, index.stop-25)), 1)
        summaries[name] = stats
    from . import early_warning
    examples = early_warning.load()[1][-61:]
    speed = np.array([-e.commit[0][4] for e in examples])
    speeds = {}
    for k, select in (('fast', speed >= 4), ('slower', speed < 4)):
        select[:25] = False
        group = panel_data(records, select)
        speeds[k] = summarize(group, old_stable[select, 1:].any(axis=1))
        speeds[k]['development_choice'] = scores(group, best)
    held = summaries['later']
    inv = held['inverse']['union']
    transfer_stats = held['nearest']
    panels = [summaries[k] for k in ('tt2280','tt2290')]
    teacher = (inv['paired'] >= 5 and inv['added'] >= 2 and inv['paired_face'] >= 3
               and all(p['inverse']['union']['paired'] > 0 for p in panels)
               and inv['paired'] >= held['shuffled']['union']['paired'] + 2)
    advance = (transfer_stats['nominal']['net'] >= 2 and transfer_stats['paired']['net'] > 0
               and all(p['nearest']['nominal']['net'] >= 0 for p in panels))
    nn, choices, _ = transfer()
    labels = {0: 'unchanged'}
    for j in range(24):
        labels[j+1] = ('shuffled ' if j >= 12 else '')+FAMILIES[j%12//4]+' '+str(GAINS[j%4])
    files = [ROOT/'PROTOCOL.md', Path(__file__), source.ROOT/'cases.json',
             Path(source.__file__), Path(__file__).with_name('early_warning.py'),
             *sorted(ROOT.glob('*.npz'))]
    pins = {str(f.resolve().relative_to(Path.cwd())): source.digest(f) for f in files}
    result = dict(pins=pins, teacher_pass=teacher, transfer_pass=advance, recipes=labels,
                  selected=best, ensembles=summaries, exploratory_speed=speeds,
                  changes=int((reused['effort'][:, 1] > 0).sum()), nn=nn.tolist(), choices=choices.tolist(),
                  shots=[dict(id=[r['panel'], r['launch'], r['leg']], nominal=np.flatnonzero(y).tolist(),
                              stable=np.flatnonzero(s).tolist()) for r,y,s in
                         zip(rows, records['legal'], paired(records), strict=True)])
    print('gates', teacher, advance, 'chosen', labels[best])
    for name, stats in summaries.items():
        print(name, stats['inverse']['union'], stats['shuffled']['union'], stats.get('nearest'))
    return result


if __name__ == '__main__':
    if sys.argv[1] == 'baseline':
        capture(0)
    elif sys.argv[1] == 'report':
        (ROOT/'results.json').write_text(json.dumps(report(), indent=2, allow_nan=False)+'\n')
    else:
        methods = {f.__name__: f for f in (probes, coordinated, nearest)}
        capture(int(sys.argv[2]), methods[sys.argv[1]], 1 if sys.argv[1] == 'nearest' else 4)
