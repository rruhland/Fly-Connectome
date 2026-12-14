"""CL007. Historical pulse authority during recovery. No deployment imports."""
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path('artifacts/cl007_early_recovery')
ACTIONS = list(product(range(5), (-.42, -.14, .14, .42)))
TIMES = ('early', 'onset', 'later')
PANELS = ('tt2260', 'tt2280', 'tt2290')
HORIZON = 40
BEFORE = 8


def cue(pre):
    def approach(x):
        return x is not None and x[1] < -.15 and x[4] < -.85
    for i, sample in enumerate(pre):
        if approach(sample['x']):
            assert i and not approach(pre[i-1]['x'])
            return len(pre) - i
    raise ValueError('Absent cue')


def interventions(tape, lead):
    assert 3 <= lead <= BEFORE and tape.shape == (HORIZON, 5)
    assert np.max(abs(tape)) <= .8 + 1.e-12
    moves = np.tile(tape, (len(TIMES), len(ACTIONS), 1, 1))
    for phase, index in enumerate((BEFORE-lead, BEFORE, BEFORE+6)):
        for j, (axis, pulse) in enumerate(ACTIONS):
            v = moves[phase, j, index:index+3, axis]
            v[:] = np.clip(v + pulse, -.8, .8)
    return np.concatenate([tape[None], moves.reshape(-1, HORIZON, 5)])


def capture(slot):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as train, tt1432_long_cut as long
    from scripts.experimental.tt4_transfer_trial import _read, _hash

    d, play = train.D, long.P
    arena, motor, sim = train.L.setup(slot)
    arena.max_steps = 1000000
    assert long.LENGTH == HORIZON
    meta, data = [], []
    pins = {}
    for plan in (train.P.B.PLAN, train.X.PLAN):
        pins[str(plan)] = _hash(plan)
        src = _read(plan)
        for group in src['groups']:
            path = Path(group['f'])
            pins[str(path)] = _hash(path)
            assert src['pins'][str(path)] == pins[str(path)]
            pt = d.read(path)['points'][group['j']]
            start = 0
            with play.T.course(arena), train.X.Z.enabled(arena), play.S.C.NEAR.local.partner.enabled([]):
                for row in group['rows']:
                    w = pt['windows'][row['leg']]
                    assert d.B.digest([w['pre'], w['ticks'][0]]) == row['packet']
                    lead = cue(w['pre'])
                    end = w['t']-BEFORE
                    assert end > start
                    play.cache._replay(arena, pt, start, end, play.R.O.advance)
                    start = end
                    args = d.args(w, motor, -BEFORE)
                    np.testing.assert_array_equal(args[1], arena.joints)
                    np.testing.assert_allclose(args[3], arena.data.ctrl[arena._arm_ids[1][2]], atol=1e-10, rtol=0)
                    cut = play.cache._Cut.capture(arena, args)
                    latch = play.V.table_contact(pt['events'], end)
                    raw = np.asarray(pt['actions'][end:end+HORIZON])[:, :5]
                    tape = np.pad(raw, ((0, HORIZON-len(raw)), (0, 0)))
                    drives = interventions(tape, lead)
                    result = long.measure(arena, sim, cut, latch, drives)
                    paid = result['legal'].astype(bool)
                    hit = result['approach'][:, 18] > 0
                    assert (paid[0], hit[0]) == (row['paid'], row['touched'])
                    error = None
                    if hit[0]:
                        exit_v = next(e['velocity'] for e in pt['events'] if e['step'] > w['t']
                                      and e.get('collider') == 'learner_racket')
                        error = float(np.max(abs(result['exit'][0, 2:5]-exit_v)))
                        assert error < 1.e-7, (row['launch'], row['leg'], error)
                    shifts = np.zeros((2, len(paid)), dtype=bool)
                    if paid.any():
                        for j, dz in enumerate((-.001, .001)):
                            alt = train.A.shifted(arena, cut, dz)
                            shifts[j, paid] = long.measure(arena, sim, alt, latch, drives[paid])['legal']
                    cut.restore(arena)
                    meta.append(dict(panel=row['panel'], launch=row['launch'], leg=row['leg'],
                                     prefix=row['prefix'], program=row['program'], cue_lead=lead,
                                     padded=HORIZON-len(raw), error=error, paid=row['paid'],
                                     file=str(path), point=group['j']))
                    data.append(dict(paid=paid, hit=hit, shifts=shifts, approach=result['approach'],
                                     departure=result['exit'], landing=result['landing'], state=cut.state,
                                     received=cut.received, latch=latch,
                                     changed=np.any(drives != tape, axis=(1, 2))))
                    print(len(data), row['panel'], row['launch'], row['leg'], flush=True)
    assert len(meta) == len({row['prefix'] for row in meta}) == 61
    path = ROOT / 'records.npz'
    np.savez_compressed(path, **{key: np.stack([d[key] for d in data]) for key in data[0]})
    (ROOT/'cases.json').write_text(json.dumps(dict(data=_hash(path), protocol=_hash(ROOT/'PROTOCOL.md'),
                                                  pins=pins, cases=meta), indent=2)+'\n')


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def load():
    raw = json.loads((ROOT/'cases.json').read_text())
    assert raw['protocol'] == digest(ROOT/'PROTOCOL.md')
    assert all(digest(f) == h for f, h in raw['pins'].items())
    assert digest(ROOT/'records.npz') == raw['data']
    with np.load(ROOT/'records.npz') as records:
        legal = records['paid']
        paired = legal & records['shifts'].all(1)
        changed = records['changed']
    rows = raw['cases']
    np.testing.assert_array_equal(legal[:, 0], [r['paid'] for r in rows])
    assert legal.shape == paired.shape == changed.shape == (61, 61)
    # A clipped pulse that changed nothing cannot rescue a fault.
    for y in (legal, paired):
        assert not ((y != y[:, :1]) & ~changed).any()
    return rows, legal, paired, changed


def fixed(legal, paired, idx):
    best = max(idx, key=lambda j: (int(paired[:, j].sum()), int(legal[:, j].sum())))
    return int(best)


def compare(y, action):
    won, old = y[:, action], y[:, 0]
    return dict(before=int(old.sum()), after=int(won.sum()), saved=int((won & ~old).sum()),
                lost=int((~won & old).sum()), net=int(won.sum()-old.sum()))


def contact_breakdown(losses, nominal, paired):
    """Exploratory only. Group by the original result, never by the intervention."""
    with np.load(ROOT/'records.npz') as records:
        hit = records['hit'][:, 0]
        vy = records['departure'][:, 0, 3]
    groups = dict(miss=~hit, nonpositive=hit & (vy <= 0),
                  slow=hit & (vy > 0) & (vy < 1), forward=hit & (vy >= 1))
    assert np.all(np.sum(list(groups.values()), axis=0) == 1)
    return {name: dict(losses=int(mask.sum()), nominal=int(nominal[mask].any(1).sum()),
                       paired=int(paired[mask].any(1).sum()))
            for name, group in groups.items() if (mask := group & losses).any()}


def analyze():
    rows, y, stable, changed = load()
    labels = np.array([r['panel'] for r in rows])
    masks = {panel: labels == panel for panel in PANELS}
    assert [int(m.sum()) for m in masks.values()] == [25, 18, 18]
    train = masks['tt2260']
    masks['later_panels'] = ~train
    assert not ({r['launch'] for r in rows if r['panel'] == 'tt2260'} &
                {r['launch'] for r in rows if r['panel'] != 'tt2260'})
    rescue = lambda a: a[:, 1:].reshape(len(rows), 3, -1).any(2) & ~y[:, :1]
    nominal, paired = rescue(y), rescue(stable)
    report = {}
    for i, name in enumerate(TIMES):
        indices = [0, *range(1+i*20, 1+(i+1)*20)]
        j = fixed(y[train], stable[train], indices)
        action = list(ACTIONS[(j-1) % len(ACTIONS)]) if j else None
        panels = {}
        for panel, mask in masks.items():
            rescues = paired[:, i] & mask
            panels[panel] = dict(n=int(mask.sum()), losses=int((mask & ~y[:, 0]).sum()),
                nominal=int(nominal[mask, i].sum()), paired=int(rescues.sum()),
                paired_ids=[[r['launch'], r['leg']] for r, use in zip(rows, rescues) if use],
                added_vs_onset=int((rescues & ~paired[:, 1]).sum()),
                lost_vs_onset=int((mask & ~paired[:, i] & paired[:, 1]).sum()),
                unique=int((rescues & (paired.sum(1) == 1)).sum()),
                changed=int(changed[mask, j].sum()), fixed=compare(y[mask], j),
                fixed_paired=compare(stable[mask], j))
        held = panels['later_panels']
        passed = (held['fixed']['net'] >= 2 and held['fixed_paired']['net'] >= 1 and
                  all(panels[p]['fixed']['net'] >= 0 for p in PANELS[1:]))
        report[name] = dict(action=action, index=j, advance_fixed=passed, panels=panels)
    early, onset, later = [report[key]['panels']['later_panels'] for key in TIMES]
    priority = None
    if early['paired'] >= max(4, onset['paired']) and early['added_vs_onset'] >= 2:
        priority = 'early'
    else:
        available = [key for key in TIMES if report[key]['panels']['later_panels']['paired'] >= 4
                     and all(report[key]['panels'][p]['paired'] for p in PANELS[1:])]
        if available:
            priority = max(available, key=lambda key: report[key]['panels']['later_panels']['paired'])
    return dict(priority=priority,
                exploratory_contact=contact_breakdown(~train & ~y[:, 0], nominal, paired),
                padded=sum(bool(r['padded']) for r in rows),
                maximum_error=max(r['error'] or 0. for r in rows), timing=report)


def flagged():
    # Secondary overlap only. No predictions or policies are refitted.
    forecasts = json.loads((ROOT.parent/'cl008_early_warning/results.json').read_text())['rows']
    records, paid, paired, _ = load()
    selected = []
    for i, (item, forecast) in enumerate(zip(records[25:], forecasts, strict=True), 25):
        assert all(item[k] == forecast[k] for k in ('panel', 'launch', 'leg'))
        assert item['paid'] == forecast['legal'] and item['cue_lead'] == forecast['lead']
        flags = [role for role in ('camera', 'combined') if forecast['predictions'][role] < .25]
        if flags:
            selected.append(dict(launch=item['launch'], leg=item['leg'], legal=item['paid'], flags=flags,
                                 legal_actions=paid[i, 1:].reshape(3, 20).sum(1).tolist(),
                                 paired_actions=paired[i, 1:].reshape(3, 20).sum(1).tolist()))
    return selected


if __name__ == '__main__' and sys.argv[1] == 'capture':
    capture(int(sys.argv[2]))
elif __name__ == '__main__' and sys.argv[1] == 'report':
    result = analyze()
    (ROOT/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    (ROOT/'overlap.json').write_text(json.dumps(flagged(), indent=2)+'\n')
    print('priority', result['priority'], 'padded', result['padded'])
    for name, metrics in result['timing'].items():
        print(name, metrics['action'], metrics['panels']['later_panels'])
