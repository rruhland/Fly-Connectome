"""CL1506. Retrieve the preferred action of the most probable prior session."""
from collections import Counter
import json
from pathlib import Path
from time import process_time

from . import lesson_identity as learner
from . import lesson_identity_score as study

ROOT = Path('artifacts/cl1506_lesson_choice')
PLAN = ROOT/'PROTOCOL.md'
PRIMARY = study.ROOT/'results.json'


class Recall(learner.Prior):
    def choice(self, probability):
        return super().choice(int(probability > .5))


def attribute(prior, rows, second):
    """Delete one chosen award or change its likelihood, preserving the earlier history."""
    events = []
    for initial in (0, 1):
        turns = study.play(prior, rows, second, initial, 'conditional')
        for i, (src, dst) in enumerate(zip(turns, turns[1:])):
            # Both counterfactuals have the very same prior, movement, and transition risk.
            missing = prior.choice(.1 + .8*src['before'])
            pooled = learner.Memory(prior, 'global')
            pooled.probability = src['before']
            pooled.observe(rows[i]['key'], src['action'], src['legal'])
            assert dst['before'] == .1 + .8*src['posterior']
            session = study.SESSIONS[(initial + dst['phase']) % 2]
            arms = rows[i+1][session]['arms']
            for label, action in [('omit', missing), ('global', pooled.choose())]:
                other = arms[second if action else 'original']
                changed = other['sent'] != dst['arm']['sent']
                assert changed == (action != dst['action'])
                events.append(dict(
                    comparison=label, order=initial, source=[src['id'], src['leg']],
                    target=[dst['id'], dst['leg']], win=src['legal'], switched=src['phase'] != dst['phase'],
                    cross_launch=src['id'] != dst['id'], changed=changed, action=dst['action'],
                    other=action, gain=int(dst['legal']) - int(other['legal']),
                    stable_gain=int(dst['stable']) - int(all(other['wins']))))

    def count(group):
        diffs = Counter(r['gain'] for r in group)
        return dict(n=len(group), changes=sum(r['changed'] for r in group),
                    gained=diffs[1], lost=diffs[-1], stable_delta=sum(r['stable_gain'] for r in group))

    summary = {}
    for label in ('omit', 'global'):
        subset = [r for r in events if r['comparison'] == label]
        summary[label] = dict(
            pooled=count(subset), wins=count([r for r in subset if r['win']]),
            faults=count([r for r in subset if not r['win']]),
            new_launch=count([r for r in subset if r['cross_launch']]),
            same_launch=count([r for r in subset if not r['cross_launch']]),
            switched=count([r for r in subset if r['switched']]),
            differences=[r for r in subset if r['changed']])
    return summary


def score():
    assert study.digest(PLAN) == '07e724a07a43f5f110ca7d683f5cf02c732a5f66fe0387cb7a092308bdcf4a7d'
    old = json.loads(PRIMARY.read_text())
    assert all(study.digest(Path(path)) == pin for path, pin in old['pins'].items())
    fixed, rows = study.split(study.load())
    prior = Recall(fixed.cues, fixed.outcomes, fixed.launches, fixed.value)
    result = study.evaluate(prior, rows)
    for second in ('alternative', 'expanded'):
        for exposure in ('all', 'openings'):
            group = rows if exposure == 'all' else [r for r in rows if r['leg'] == 0]
            panel = result[second][exposure]
            assert panel['ceilings'] == old[second][exposure]['ceilings']
            panel['attribution'] = attribute(prior, group, second)
    return result


def main():
    result = score()
    files = [*study.PINS, PLAN, PRIMARY, Path(study.__file__), Path(learner.__file__), Path(__file__)]
    result['pins'] = {str(p.resolve().relative_to(Path.cwd())):study.digest(p) for p in files}
    result['cpu'] = process_time()
    with (ROOT/'results.json').open('x') as f:
        json.dump(result, f, allow_nan=False, separators=(',', ':'))
        f.write('\n')
    print(result['decision'], result['gates'], result['cpu'])


if __name__ == '__main__':
    main()
