"""Replay a sequential, partial-feedback choice of two fixed direct strokes."""
import argparse
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
from math import exp, sqrt
from pathlib import Path
from random import Random
from statistics import mean

from . import tt1420_stroke_pairs as pairs


OUTPUT = Path('artifacts/tt1421_stroke_reuse/summary.json')
SEEDS = range(32)
OLD, BLOCK = 0, 1
METRICS = ('awards', 'gated_awards', 'standard_awards', 'block_plays', 'saves', 'spoils')
ROLES = ('seeded', 'cold', 'seeded_frozen', 'incumbent', 'fixed_block')


def camera_key(onset):
    """TT1272's public crossing, speed, bounce depth, lateral speed and timing."""
    x, y, z, vx, vy, vz = onset
    bounce = (vz + sqrt(max(0., vz ** 2 + 19.62 * (z - .78)))) / 9.81
    crossing = (-1.35 - y) / vy
    return ((x + vx * crossing) / .25, -vy / .65, (-y - vy * bounce) / .15,
            vx / 1.15, (crossing - bounce) / .04)


@dataclass
class Selector:
    """TT823's action-specific Gaussian weighting and Beta(2,1) prior."""
    lessons: list = field(default_factory=list)

    def choose(self, onset, forced=None):
        if not pairs.eligible(onset):
            return OLD
        if forced is not None:
            return forced
        key = camera_key(onset)
        wins, trials = [2., 2.], [3., 3.]
        for previous, action, award in self.lessons:
            weight = exp(-.5 * sum((x - y) ** 2 for x, y in zip(key, previous, strict=True)))
            wins[action] += weight * award
            trials[action] += weight
        return BLOCK if wins[BLOCK] / trials[BLOCK] > wins[OLD] / trials[OLD] else OLD

    def observe(self, onset, action, award):
        if pairs.eligible(onset):
            self.lessons.append((camera_key(onset), action, award))


def replay(rows, selector, seed, exploration, *, learn, fixed=None):
    """Issue one action before looking up its reward, with separate audit below."""
    rng = Random(seed)
    trace = []
    for row in rows:
        explore = pairs.eligible(row.onset) and rng.random() < exploration
        forced = rng.randrange(2) if explore else None
        action = selector.choose(row.onset, forced if fixed is None else fixed)
        award = row.awards[action]
        assert isinstance(award, bool)
        trace.append(dict(action=action, award=award, explore=explore and fixed is None))
        if learn:
            selector.observe(row.onset, action, award)
    return trace


def audit(rows, trace):
    """Compare to the incumbent only after the sequential trajectory finishes."""
    out = dict.fromkeys(METRICS, 0)
    for row, attempt in zip(rows, trace, strict=True):
        action, award = attempt['action'], attempt['award']
        gated = pairs.eligible(row.onset)
        out['awards'] += award
        out['gated_awards' if gated else 'standard_awards'] += award
        out['block_plays'] += action == BLOCK
        out['saves'] += award and not row.awards[OLD]
        out['spoils'] += not award and row.awards[OLD]
    return out


def seed_run(practice, assessment, seed):
    learner = Selector()
    warm = replay(practice, learner, seed, .5, learn=True)
    practice_traces = dict(online=warm)
    for role, action in (('incumbent', OLD), ('fixed_block', BLOCK)):
        practice_traces[role] = replay(practice, Selector(), seed, 0., learn=False, fixed=action)

    frozen = Selector(learner.lessons.copy())
    traces = {}
    for role, model in zip(ROLES, (learner, Selector(), frozen, Selector(), Selector()), strict=True):
        fixed = {'incumbent': OLD, 'fixed_block': BLOCK}.get(role)
        # Disjoint practice/assessment random streams. All adaptive roles in an
        # assessment see the same exploration coin and action at every eligible cue.
        traces[role] = replay(assessment, model, seed + len(SEEDS), .25,
                              learn=role in ('seeded', 'cold'), fixed=fixed)
    return dict(seed=seed, practice=practice_traces, assessment=traces)


def summarize(rows, traces):
    results = {}
    for role in traces[0]:
        outcomes = [audit(rows, trace[role]) for trace in traces]
        results[role] = {m: dict(mean=mean(o[m] for o in outcomes),
                                 range=[min(o[m] for o in outcomes), max(o[m] for o in outcomes)])
                         for m in METRICS}
    return results


def report():
    practice, assessment, pins = pairs.load()
    for source in (Path(pairs.__file__), Path(__file__)):
        pins[str(source.resolve().relative_to(Path.cwd()))] = sha256(source.read_bytes()).hexdigest()
    runs = [seed_run(practice, assessment, seed) for seed in SEEDS]
    practice_summary = summarize(practice, [v['practice'] for v in runs])
    assessment_summary = summarize(assessment, [v['assessment'] for v in runs])
    paired = {}
    for control in ROLES[1:]:
        deltas = [audit(assessment, v['assessment']['seeded'])['gated_awards']
                  - audit(assessment, v['assessment'][control])['gated_awards'] for v in runs]
        paired[control] = dict(ahead=sum(x > 0 for x in deltas), tied=deltas.count(0),
                               behind=sum(x < 0 for x in deltas))
    return dict(pins=pins, practice_rows=[asdict(r) for r in practice],
                assessment_rows=[asdict(r) for r in assessment], runs=runs,
                practice=practice_summary, assessment=assessment_summary, seeded_paired=paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n')
    for stage in ('practice', 'assessment'):
        print(stage, {role: v['gated_awards']['mean'] for role, v in result[stage].items()})
    print(result['seeded_paired'])


if __name__ == '__main__':
    main()
