"""CL1466. A shared pitch equilibrium learned from successive optical flights.

The first part uses only delivered marks, references and activation status.
The physical evaluator is imported only by main().
"""
from dataclasses import dataclass
from itertools import product
import gzip
import json
import math
from pathlib import Path

import numpy as np

from .departure_turns import turns
from .handle_reach import cpu, pins

ROOT = Path('artifacts/cl1466_pitch_equilibrium')
SOURCE = ROOT.parent/'cl1442_renew_motion'
BRANCH = ROOT.parent/'cl1458_support_hold'
ROLES = ('unchanged', 'no_memory', 'learned', 'wrong_lesson', 'reverse')
MENU = tuple(range(-16, 17, 4))
GRID = np.array(list(product(MENU[::2], repeat=3)))
STRESS = {'actual': (0., 0), 'left': (-.010, 0), 'right': (.010, 0),
          'minus': (0., -1), 'plus': (0., 1)}
STEP = 360/4096


@dataclass(frozen=True)
class Arc:
    index: int
    vy: float
    landing: float
    lead: float


def arcs(stream):
    """First two distinct ascending flights. Never replace a missing first arc."""
    last, falling, first = -math.inf, False, None
    for i, (now, active, marks) in enumerate(stream):
        for m in marks:
            if m is None:
                continue
            t = m['t']-.5
            if not last < t <= now+1e-8:
                raise ValueError('Invalid mark time')
            gap, last = t-last, t
            if m['vz'] < -.28:
                falling = True
            if not active:
                continue
            if first is None:
                if falling and m['vz'] > .28:
                    first = m
                continue
            if not .005 < gap <= .085:
                return
            vz = (m['z']-first['z'])/gap-4.905*gap
            a = vz*vz+19.62*(m['z']-.026)
            if a <= 0:
                return
            left = (vz+math.sqrt(a))/9.81
            lead = 30*(t-.040+left-now)
            if not 0 < lead <= 14:
                return
            vy = (m['y']-first['y'])/gap
            yield Arc(i, vy, m['y']+left*vy, lead)
            first, falling = None, False


@dataclass
class Drift:
    total: float = 0.
    count: int = 0

    @property
    def mean(self):
        return self.total/(self.count+2)

    def update(self, first, second):
        if first is None or second is None:
            return None
        if second.index <= first.index:
            raise ValueError('Reversed lesson')
        change = second.vy-first.vy
        self.count += 1
        self.total += change
        return change


def shift(cue, drift):
    if cue is None:
        return 0
    err = cue.vy+drift+.35*cue.landing/.25
    amount = .6*max(abs(err)-.04, 0.)/(2.7*3*math.radians(STEP))
    return -int(math.copysign(min(14, round(amount)), err))


def offsets(cue, drift):
    s = shift(cue, drift)
    return (0, shift(cue, 0.), s, shift(cue, -drift), -s)


def move(commands, origin, stop, cue, choices):
    """Batched independent incremental commands. No future reference lookahead."""
    out = np.tile(commands, (len(choices), 1, 1))
    if cue is None:
        return out
    if not 1 <= cue.index < stop <= len(commands):
        raise ValueError('Inactive cue')
    previous = out[:, cue.index-1, 1:4]
    lower, upper = np.maximum(-34, origin-34), np.minimum(34, origin+34)
    desired = np.asarray(choices)
    if desired.ndim == 1:
        desired = desired[:, None]
    if desired.shape[1] not in (1, 3):
        raise ValueError('Invalid equilibrium')
    bias = np.zeros_like(desired)
    for j in range(cue.index, stop):
        bias += np.clip(desired-bias, -4, 4)
        previous = np.clip(commands[j, 1:4]+bias, np.maximum(lower, previous-8),
                           np.minimum(upper, previous+8))
        out[:, j, 1:4] = previous
    out[:, stop:, 1:4] = previous[:, None]
    return out


def runs(hits):
    powered = (hits[:, 1:, 0] > .05) & (hits[:, 1:, 1] >= .045)
    return np.cumprod(powered, axis=1).sum(axis=1)


def motion(u, start, stop):
    a = u[:, start-1:stop]
    v = np.diff(a, axis=1)
    change = np.diff(v, axis=1, prepend=0)
    rapid = [[sum(fast for _, fast in turns(x*STEP).values()) for x in block.T]
             for block in a]
    return dict(rapid=rapid, mean_square=(change**2).mean((1, 2)).tolist(),
                travel=abs(v).sum((1, 2)).tolist(), ticks=stop-start)


def marks(trace, bias, delta, first):
    """Evaluator-only sensor perturbations. No physical fields reach the readout."""
    for t in trace:
        obs = t['obs']
        delivered = [None if not m else dict(m, y=m['y']+bias+delta*max(
            0., m['t']-.5-.040-first)) for m in obs['samples']]
        yield obs['now'], t['started'] and not t['stopped'], delivered


def outcome(test, where, p, u, detailed):
    h, z = test(p, u), where(p, u)
    assert (h[:, -1, 3] == 0).all()
    assert (h[:, 0] == h[0, 0]).all() and (z[:, 0] == z[0, 0]).all()
    n = runs(h)
    info = dict(runs=n[:len(ROLES)].tolist())
    if detailed:
        i = np.arange(len(ROLES))
        miss = h[i, 1+n[i]]
        info.update(menu=n[len(ROLES):].tolist(),
                    vy=z[i, 1, 1].tolist(), touch=(h[i, 1, 3] > 0).tolist(),
                    speed=h[i, 1, 0].tolist(), rise=h[i, 1, 1].tolist(),
                    third_radius=z[i, 2, 2].tolist(),
                    failure=['miss' if not t else 'speed' if v <= .05 else 'rise'
                             for v, _, _, t, _ in miss])
    return info


def one(test, where, record, raw, memory):
    assert raw['seed'] == record['seed'] and raw['offer'] == record['offer']
    trace = raw['trace'][record['cut']:]
    tape = np.array(record['commands'][0], dtype=int)
    np.testing.assert_array_equal(tape*STEP, [t['issued'] for t in trace])
    start, stop = record['lock'], record['length']
    assert start == next(i for i, t in enumerate(trace) if t['started'])
    assert stop == next((i for i, t in enumerate(trace) if t['stopped']), len(trace))
    origin = tape[start-1]
    p = np.array(record['params'])
    normal = where(p, tape[None])[0, 0]
    base = dict(seed=record['seed'], room=record['group'], offer=record['offer'],
                prior=memory.mean, lessons=memory.count)
    opportunities = []
    for name, (bias, spin) in STRESS.items():
        q = p.copy()
        q[-4] += spin
        first = where(q, tape[None])[0, 0]
        np.testing.assert_array_equal(normal[2:], first[2:])
        stream = arcs(marks(trace, bias, first[1]-normal[1], first[3]))
        cue = next(stream, None)
        shifts = offsets(cue, memory.mean)
        actual = name == 'actual'
        u = move(tape, origin[1:4], stop, cue, shifts+(MENU if actual else ()))
        assert abs(u).max() <= 34 and abs(u-origin).max() <= 34
        assert abs(np.diff(u, axis=1)).max() <= 8
        if cue:
            assert trace[cue.index]['obs']['now'] > first[3]
            assert (u[:, :cue.index] == tape[:cue.index]).all()
        assert (u[0] == tape).all() and (u[:, :, ::4] == tape[:, ::4]).all()
        assert (u[:, stop:] == u[:, stop-1:stop]).all()
        grade = outcome(test, where, q, u, actual)
        base[name] = dict(grade, offsets=shifts)
        if not bias:
            all_u = move(tape, origin[1:4], stop, cue, GRID)
            assert (all_u[len(GRID)//2] == tape).all()
            assert abs(all_u).max() <= 34 and abs(all_u-origin).max() <= 34
            assert abs(np.diff(all_u, axis=1)).max() <= 8
            assert (all_u[:, stop:] == all_u[:, stop-1:stop]).all()
            h = test(q, all_u)
            assert (h[:, 0] == h[0, 0]).all()
            options = runs(h)
            assert options[len(GRID)//2] == grade['runs'][0]
            opportunities.append(options)
            if actual and options[len(GRID)//2]:
                vy = abs(where(q, all_u)[:, 1, 1])
                better = (options > 0) & (vy < vy[len(GRID)//2]-1.e-9)
                base['closer'] = dict(count=int(better.sum()),
                                      score=int(options[better].max(initial=0)),
                                      stillest=int(options[np.where(options > 0, vy, np.inf).argmin()]))
        if actual:
            assert grade['menu'][MENU.index(0)] == grade['runs'][0]
            base.update(cue=vars(cue) if cue else None,
                        movement=motion(u[:len(ROLES)], start, stop))
            lesson = cue, next(stream, None)
    base['opportunity'] = opportunity(np.array(opportunities))
    base['grid_scores'] = np.array(opportunities).tolist()
    base['lesson'] = memory.update(*lesson)
    return base


def opportunity(data):
    common = (GRID == GRID[:, :1]).all(1)
    level = GRID.sum(1) == 0
    def best(x):
        return [int(x[len(GRID)//2]), int(x[common].max()), int(x[level].max()), int(x.max())]
    return dict(factual=best(data[0]), robust=best(data.min(0)))


def counts(n, rows):
    a = np.array(n)
    return dict(hits=a.sum(0).tolist(), median=np.median(a, axis=0).tolist(),
                reached={str(j): (a >= j).sum(0).tolist() for j in [1, 2, 3, 4, 8]},
                per_room=a.reshape(4, 8, -1).sum(1).tolist(),
                first=a[::8].tolist(), later=a.reshape(4, 8, -1).sum(0).tolist(),
                gained=np.maximum(0, a-a[:, :1]).sum(0).tolist(),
                lost=np.maximum(0, a[:, :1]-a).sum(0).tolist(),
                better=[[r['seed'] for r, x in zip(rows, a) if x[i] > x[0]] for i in range(a.shape[1])],
                worse=[[r['seed'] for r, x in zip(rows, a) if x[i] < x[0]] for i in range(a.shape[1])])


def preserve(grid):
    """One action across releases and spins. Zero offset remains eligible."""
    neutral = grid[:, :, [len(GRID)//2]]
    valid = np.flatnonzero((grid >= neutral).all((0, 1)))
    total = grid.sum((0, 1))
    norm = (GRID*GRID).sum(1)
    pick = min(valid, key=lambda i: (-total[i], norm[i], i))
    return dict(offset=GRID[pick].tolist(), index=int(pick), eligible=len(valid))


def transfer(rows):
    grid = np.array([r['grid_scores'] for r in rows])
    rooms = np.array([r['room'] for r in rows])
    one = preserve(grid)
    factual = preserve(grid[:, :1])
    cv = np.empty(len(rows), dtype=int)
    choices = []
    for g in range(4):
        use = rooms == g
        selected = preserve(grid[~use])
        choices.append(selected)
        cv[use] = selected['index']
    j = np.arange(len(rows))
    selected = np.column_stack((grid[:, 0, len(GRID)//2], grid[:, 0, factual['index']],
                                grid[:, 0, one['index']], grid[j, 0, cv]))
    return dict(common_factual=factual, common_all=one, held_out=choices,
                scores=counts(selected, rows))


def summarize(rows):
    assert len(rows) == 32
    d = {name: counts([r[name]['runs'] for r in rows], rows) for name in STRESS}
    n = np.array([r['actual']['runs'] for r in rows])
    common = (n > 0).all(1)
    vy = np.array([r['actual']['vy'] for r in rows])
    moves = [r['movement'] for r in rows]
    seconds = sum(a['ticks'] for a in moves)/30
    rapid = np.array([r['rapid'] for r in moves])
    grid = {k: counts([r['opportunity'][k] for r in rows], rows) for k in ('factual', 'robust')}
    fixed = [r for r in rows if r['actual']['runs'][0] > 0]
    opportunity_rows = [r for r in fixed if r['closer']['count']]
    d.update(transfer=transfer(rows), cues=sum(r['cue'] is not None for r in rows),
             lessons=sum(r['lesson'] is not None for r in rows),
             shared=int(common.sum()), departure=abs(vy[common]).mean(0).tolist() if common.any() else None,
             changed=(np.array([r['actual']['offsets'] for r in rows]) != 0).sum(0).tolist(),
             lost_seconds=((n == 0) & (n[:, :1] > 0)).sum(0).tolist(),
             failure={label: (np.array([r['actual']['failure'] for r in rows]) == label).sum(0).tolist()
                      for label in ('miss', 'speed', 'rise')},
             rapid=rapid.sum(0).tolist(), rapid_s=(rapid.sum((0, 2))/seconds).tolist(),
             seconds=seconds, mean_square=np.average([m['mean_square'] for m in moves], axis=0,
                                                    weights=[m['ticks'] for m in moves]).tolist(),
             travel=np.array([m['travel'] for m in moves]).sum(0).tolist(),
             menu=sum(max(r['actual']['menu']) for r in rows), grid=grid,
             unchanged={str(k): sum(r['opportunity']['factual'][3] == k and
                                    r['actual']['runs'][0] == k for r in rows) for k in [1, 2]},
             closer=dict(powered=len(fixed), possible=len(opportunity_rows),
                         better=sum(r['closer']['score'] > r['actual']['runs'][0] for r in opportunity_rows),
                         stillest=sum(r['closer']['stillest'] for r in fixed),
                         original=sum(r['actual']['runs'][0] for r in fixed)))
    return d


def passes(d):
    raw = d['actual']
    return (raw['hits'][2] > max(raw['hits'][:2])
            and raw['reached']['2'][2] > raw['reached']['2'][0]
            and all(a[2] >= a[0] for a in raw['first'])
            and d['rapid_s'][2] <= d['rapid_s'][0]
            and all(d[k]['hits'][2] > d[k]['hits'][0] for k in STRESS))


def main():
    from . import sliding_impact as fork, handle_reach_score as physics
    summary = BRANCH/'results.json'
    expected = json.loads(summary.read_text())['pins']
    files = {Path(__file__), ROOT/'PROTOCOL.md', Path('tests/test_pitch_equilibrium.py'),
             Path(physics.__file__), Path(physics.motor.__file__), Path(fork.__file__),
             Path(fork.sim.__file__), fork.CONTACT, fork.sim.CPP,
             Path(__file__).with_name('departure_turns.py'), summary}
    d = dict(roles=ROLES, menu=MENU, grid_roles=['original', 'common', 'zero_sum', 'independent'],
             stats={}, rows={}, audit={})
    with fork.runtime() as test, physics.radii(fork) as where:
        for mode in ('vision', 'frozen'):
            for panel in ('cl1434', 'cl1420'):
                key = panel+'_'+mode
                rows, audit = [], []
                for g in range(4):
                    start = BRANCH/f'{key}_{g}.json'
                    tape = SOURCE/panel/mode/'local'/f'part-{g}.json.gz'
                    for point in (start, tape):
                        assert pins({point})[str(point)] == expected[str(point)]
                        files.add(point)
                    launches = json.loads(start.read_text())['rows']
                    raw = json.loads(gzip.decompress(tape.read_bytes()))
                    assert len(raw) == 9 and not any(s['started'] for s in raw[8]['trace'])
                    audit.append(fork.verify(test, launches))
                    memory = Drift()
                    for i, (record, original) in enumerate(zip(launches, raw[:8], strict=True)):
                        assert record['offer'] == i and record['group'] == g
                        rows.append(one(test, where, record, original, memory))
                d['rows'][key], d['audit'][key] = rows, audit
                s = d['stats'][key] = summarize(rows)
                print(key, s['actual']['hits'], s['grid']['factual']['hits'],
                      s['grid']['robust']['hits'], s['closer'], cpu(), flush=True)
    hashes = pins(files)
    assert all(expected[k] == value for k, value in hashes.items() if k in expected)
    d.update(pins=hashes, cpu=cpu(), accepted=all(passes(d['stats'][p+'_vision'])
                                                  for p in ('cl1434', 'cl1420')))
    (ROOT/'results.json').write_text(json.dumps(d, allow_nan=False, sort_keys=True)+'\n')


if __name__ == '__main__':
    main()
