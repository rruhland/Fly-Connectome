"""Run the TT811 public learner against broader native far replies on historical starts."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np

from . import tt256_reachable_opponent as reach
from . import tt272_reachable_coverage as coverage
from . import tt352_high_learning as mixed
from . import tt354_shared_far_flight as flight
from . import tt811_fresh_intercept as learner
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes

ROOT = Path('artifacts/tt817_mixed_practice')
PLAN = ROOT/'protocol.json'
SEED = 817121226
CPU_BUDGET = 325
FAMILIES = ('high', 'ordinary', 'left', 'forward_low', 'right')
STOCK_DRAW = learner.S.C.plan.DRAW
OP = mixed.OP


def family(card, leg):
    return FAMILIES[(card['index'] + leg - 1) % len(FAMILIES)] if leg else 'ordinary'


def portfolio(card, leg, fallback=True):
    requested = family(card, leg)
    random = np.random.default_rng([card['reply_seed'], leg, SEED])
    options = []
    if requested == 'high':
        options.append(next(OP.atlas().route_goals('high_new', random)))
    if requested != 'ordinary':
        options.append(dict(sector=requested, target=OP.old.sector_sample(requested, random)))
    if fallback or not options:
        options.append(dict(sector='core', target=list(STOCK_DRAW(card, leg))))
    return [dict(row, rank=i) for i, row in enumerate(options)]


def draw(card, leg):
    return portfolio(card, leg)[0]['target']


class Partner(mixed.high.Partner):
    """Use the current arena and the existing sector and pooled-high far solvers."""

    def reset(self, **settings):
        super().reset(**settings)
        self.high_log = []
        self.attempts = []
        self.study_leg = None

    def advance(self):
        request = self.requests[-1] if self.requests else None
        a = self.arena
        if a.card is not None and a._last_hitter == 1 and a.velocity[1] > .32 and self.reception != a.contacts:
            broaden = family(a.card, len(self.requests)) != 'ordinary'
        else:
            broaden = request is not None and 'portfolio' in request
        if broaden:
            OP.CellPartner.advance(self)
        else:
            reach.ReachablePartner.advance(self)

    def _plan(self, *args, **kwargs):
        req = self.requests[-1]
        if 'portfolio' in req:
            self.study_leg = req['leg'] if family(self.arena.card, req['leg']) == 'high' else None
            return super()._plan(*args, **kwargs)
        return reach.ReachablePartner._plan(self, *args, **kwargs)

    def _outgoing(self, *args, **kwargs):
        if 'portfolio' in self.requests[-1]:
            return super()._outgoing(*args, **kwargs)
        return reach.ReachablePartner._outgoing(self, *args, **kwargs)


@contextmanager
def broadened(arena):
    stats = Counter()
    partner = Partner(arena, fallback=True)
    with (patch.object(arena, 'partner', partner), patch.object(OP, 'portfolio', portfolio),
          patch.object(learner.S.C.plan, 'DRAW', draw), flight.enabled(stats)):
        yield stats


def seal():
    if PLAN.exists():
        plan = _read(PLAN)
        if any(_hash(Path(path)) != sha for path, sha in plan['pins'].items()):
            raise ValueError('A pinned input changed')
        return plan

    warm = learner.ROOT/'carry-23.json.gz'
    summary = learner.ROOT/'summary.json'
    history = _read(summary)['results']['carry']
    state = _read(warm)['end']
    if history['files'][-1] != _hash(warm) or state['n'] != history['end']:
        raise ValueError('Expected the audited TT811 carry exit')

    historical_practice = mixed.path_for('practice')
    former = _read(historical_practice)
    latter = _read(learner.PLAN)['deck']
    cases = []
    for source, roster in ((historical_practice, former), (learner.PLAN, latter)):
        for card in roster['assessment'][:6]:
            cases.append(dict(source=str(source), card=card, shot=roster['shots'][str(card['id'])]))

    files = [Path(__file__), historical_practice, learner.PLAN, summary, warm, OP.ATLAS, OP.ROUTES,
             OP.stock.ROUTE_INDEX, *OP.OFFER_SOURCES, mixed.high.narrow.prior.DIAG]
    files.extend(Path(m.__file__) for m in (learner, learner.D, learner.C, learner.T, mixed, mixed.high,
                                           mixed.high.narrow, OP, OP.old, OP.stock, reach, flight,
                                           learner.S.C.NEAR.local.partner))
    plan = dict(cases=cases, start=state, families=list(FAMILIES), cpu_budget=CPU_BUDGET,
                pins={str(path.resolve().relative_to(Path.cwd())): _hash(path) for path in files},
                design='Six historical TT352 practice starts followed by the first six TT811 starts. '
                       'One complete native point per assigned start, independently of its outcome. '
                       'Keep measured launches and opening replies. Rotate high, ordinary, left, forward '
                       'low and right on earned physical receptions with the original TT478 target as fallback. '
                       'Carry the TT811 exit with live public timing credit across the whole course. '
                       'Check the CPU budget between points; unplayed assignments are reported.')
    ROOT.mkdir(parents=True, exist_ok=True)
    _write(PLAN, plan)
    return plan


def record_path(index):
    return ROOT/f'point-{index:02}.json.gz'


def play(core):
    plan = seal()
    S, T, C = learner.S, learner.T, learner.C
    S.C.worker([core])
    arena = S.M.WORLD[0][0]
    arena.max_steps = 1_000_000
    motor = learner.D.Motor()
    memory = learner.memory('carry', plan)
    spent = 0.
    protocol = _hash(PLAN)
    with learner.context(), broadened(arena) as shared:
        for i, assignment in enumerate(plan['cases']):
            file = record_path(i)
            start = memory.state()
            if file.exists():
                row = _read(file)
                if row['start'] != start or row['protocol'] != protocol:
                    raise ValueError('Discontinuous practice memory or changed protocol')
                memory = learner.memory('carry', plan, row['end'])
                spent += row['cpu_s']
                continue
            if spent >= plan['cpu_budget']:
                break
            t0, wall0 = process_time(), perf_counter()
            card, shot = assignment['card'], assignment['shot']
            before = shared.copy()
            point = T.point(card, shot, 0, 0, motor, memory)
            if point['reason'] == 'timeout':
                raise ValueError('Native point exceeded the referee limit')
            shadow, trace = C.verify(dict(points=[point]), motor, learner.memory('carry', plan, start), live=True)
            if shadow.state() != memory.state():
                raise ValueError('Public replay did not reproduce timing memory')
            row = dict(protocol=protocol, index=i, start=start, end=memory.state(), point=point, trace=trace,
                       high_search=arena.partner.high_log, shared_flight=dict(shared-before),
                       cpu_s=process_time()-t0, wall_s=perf_counter()-wall0)
            _write(file, row)
            spent += row['cpu_s']
            print(card['id'], point['closing_count'], point['offers'], memory.n, round(row['cpu_s'], 1), flush=True)
            report()


def native_rows(point, *, pilot):
    deliveries = point['placements']['delivered']
    requests = point['placements']['requested']
    outcomes = rally_outcomes(point['events'])
    for d, outcome in zip(deliveries, outcomes, strict=True):
        if d['near_landed'] != outcome['legal'] or d['far_contact'] is None:
            raise ValueError('Native events disagree with measured placements')
        leg = d['leg']
        req = requests[leg]
        contact = d['near_contact']
        yield dict(leg=leg, requested=family(point['card'], leg) if pilot else 'ordinary',
                   committed=req.get('selected_sector'), legal=bool(outcome['legal']), answered=bool(outcome['powered']),
                   contact=contact and contact['ball'], contact_speed=contact and float(np.linalg.norm(contact['incoming'])),
                   line=d['receive_line'] and d['receive_line']['xyz'],
                   line_speed=d['receive_line'] and float(np.linalg.norm(d['receive_line']['velocity'])),
                   bounce=d['near_bounce']['location'])


def summarize(rows, grid):
    delivered = [dict(r, case=i) for i, pt, pilot in rows for r in native_rows(pt, pilot=pilot)]
    contacts = [r for r in delivered if r['contact'] is not None]
    hits = [(r['case'], r['contact'], r['legal']) for r in delivered]
    def distribution(samples):
        if not len(samples):
            return None
        return np.round(np.quantile(samples, [0., .1, .5, .9, 1.], axis=0), 5).tolist()

    def totals(sample):
        n = sum(r['legal'] for r in sample)
        a = sum(r['answered'] for r in sample)
        return dict(deliveries=len(sample), contacts=sum(r['contact'] is not None for r in sample),
                    legal=n, answered=a, reply_rate=a/n if n else None)

    sectors = {}
    for name in FAMILIES:
        sample = [r for r in delivered if r['leg'] and r['requested'] == name]
        sectors[name] = dict(**totals(sample), committed=dict(Counter(str(r['committed']) for r in sample)))
    thresholds = dict(high=lambda x: x[2]>=1.25, low=lambda x: x[2]<1.,
                      left=lambda x: x[0]<-.30, right=lambda x: x[0]>.30)
    return dict(**totals(delivered), by_request=sectors,
                spatial_quantiles_m=distribution([r['contact'] for r in contacts]),
                line_quantiles_m=distribution([r['line'] for r in delivered if r['line'] is not None]),
                speed_quantiles_mps=distribution([r['contact_speed'] for r in contacts]),
                line_speed_quantiles_mps=distribution([r['line_speed'] for r in delivered if r['line'] is not None]),
                actual={k: dict(touches=sum(f(r['contact']) for r in contacts),
                                legal=sum(f(r['contact']) and r['legal'] for r in contacts)) for k, f in thresholds.items()},
                grid=coverage.analyze(grid, hits, coverage.GRIDS[0]), deliveries_by_case=delivered)


def report():
    plan = _read(PLAN)
    completed, files = [], {}
    for i, assigned in enumerate(plan['cases']):
        file = record_path(i)
        if not file.exists():
            break
        row = _read(file)
        if (row['index'] != i or row['point']['card'] != assigned['card'] or
                row['point']['shot'] != assigned['shot'] or row['protocol'] != _hash(PLAN)):
            raise ValueError('Practice record does not match the sealed assignment')
        completed.append(row)
        files[str(file)] = _hash(file)
    grid = coverage.calibration()
    baseline = []
    for i in range(learner.N):
        file = learner.ROOT/f'carry-{i:02}.json.gz'
        if not file.exists():
            continue
        files[str(file)] = _hash(file)
        baseline.extend((i, point, False) for point in _read(file)['points'])
    result = dict(protocol=_hash(PLAN), files=files, planned=len(plan['cases']), completed=len(completed),
                  unplayed=[r['card']['id'] for r in plan['cases'][len(completed):]],
                  scores=[r['point']['closing_count'] for r in completed], start=plan['start']['n'],
                  end=completed[-1]['end']['n'] if completed else None,
                  cpu_s=sum(r['cpu_s'] for r in completed), wall_s=sum(r['wall_s'] for r in completed),
                  practice=summarize([(i, r['point'], True) for i, r in enumerate(completed)], grid),
                  tt811=summarize(baseline, grid))
    _write(ROOT/'summary.json', result)
    return result


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('seal', 'play', 'report'))
    parser.add_argument('--core', type=int, default=0)
    args = parser.parse_args()
    if args.stage == 'play':
        play(args.core)
    elif args.stage == 'seal':
        seal()
    else:
        report()
