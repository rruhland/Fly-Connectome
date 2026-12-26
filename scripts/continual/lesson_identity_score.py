"""CL1504. Matched branch evaluator. No native simulator or training dependencies."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import process_time

from . import lesson_identity as learner

ROOT = Path('artifacts/cl1504_lesson_identity')
BASE = Path('artifacts/cl1493_interactive_credit/branches.json')
TRANSFER = Path('artifacts/cl1498_impact_speed/branches.json')
PINS = {
    BASE: '66c929e6bc11cf99942c46027cefb29c953c813893681961a958ff2e37b948f6',
    TRANSFER: 'f561317dc40d87368f4ba18cb9eb901e1e6cf7752b1be705e51574e75cc1ae35',
    ROOT/'PROTOCOL.md': 'defa67b43615eae7e85c355798f0a84378a49c46e28a4ebec8e6209e802c10ef',
}
SESSIONS = ('stock', 'medium')
AUDITS = ('conditional', 'global', 'exchanged', 'frozen')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load():
    for path, pin in PINS.items():
        if digest(path) != pin:
            raise ValueError(f'Changed source {path}')
    base, expanded = [json.loads(p.read_text()) for p in (BASE, TRANSFER)]
    assert not base['missing'] and not expanded['missing'] and base['delay'] == 2
    assert base['heights'] == [0., -.001, .001]
    rows = base['rows']
    ordering = [(r['game'], r['leg']) for r in rows]
    assert ordering == sorted(set(ordering)) and len(ordering) == 93
    launches = {r['id']: r['game'] for r in rows if r['leg'] == 0}
    assert len(launches) == 24 and set(launches.values()) == set(range(24))
    for r, alt in zip(rows, expanded['rows'], strict=True):
        assert launches[r['id']] == r['game']
        assert all(r[k] == alt[k] for k in ('game', 'id', 'leg'))
        for s in SESSIONS:
            arms, other = r[s]['arms'], alt[s]['arms']
            for k in ('wins', 'steps', 'sent', 'legal', 'contact'):
                assert arms['alternative'][k] == other['alternative'][k]
            arms['expanded'] = other['expanded']
            assert all(a['legal'] == a['wins'][0] and len(a['wins']) == 3 for a in arms.values())
            assert len({a['sent'] for a in arms.values()}) == 3
    return rows


def split(rows):
    practice, held = [r for r in rows if r['game'] < 8], [r for r in rows if r['game'] >= 8]
    launches = [r['id'] for r in practice]
    if set(launches).intersection(r['id'] for r in held):
        raise ValueError('Shared practice and evaluation launch')
    labels = [[[r[s]['arms'][a]['legal'] for a in ('original', 'alternative')]
               for s in SESSIONS] for r in practice]
    prior = learner.Prior.fit([r['key'] for r in practice], labels, launches)
    return prior, held


def phase(game):
    return int(game >= 12) + int(game >= 20)


def play(prior, rows, second, initial, role):
    """Only the selected nominal award and public cue reach the memory."""
    agent = learner.Memory(prior, role)
    turns = []
    for row in rows:
        if role == 'reset' and row['leg'] == 0:
            agent = learner.Memory(prior, 'reset')
        action = agent.choose()
        before = agent.probability
        block = phase(row['game'])
        session = (initial+block) % 2
        arms = row[SESSIONS[session]]['arms']
        arm = arms[second if action else 'original']
        posterior = agent.observe(row['key'], action, arm['legal'])
        turns.append(dict(id=row['id'], leg=row['leg'], phase=block, order=initial,
                          before=before, action=action, legal=arm['legal'], stable=all(arm['wins']),
                          posterior=posterior, arm=arm))
    return turns


def totals(turns):
    return dict(n=len(turns), legal=sum(t['legal'] for t in turns),
                stable=sum(t['stable'] for t in turns), second=sum(t['action'] for t in turns),
                openings=sum(t['legal'] for t in turns if t['leg'] == 0))


def contrast(turns, other):
    """Count local direct effects with repeated copies of one launch removed together."""
    gained, lost, changes = [], [], 0
    delta = {}
    for a, b in zip(turns, other, strict=True):
        assert (a['id'], a['leg'], a['order']) == (b['id'], b['leg'], b['order'])
        changes += a['action'] != b['action']
        diff = int(a['legal']) - int(b['legal'])
        delta[a['id']] = delta.get(a['id'], 0) + diff
        if diff:
            (gained if diff > 0 else lost).append([a['order'], a['id'], a['leg']])
    return dict(changes=changes, gained=gained, lost=lost,
                trimmed=sum(delta.values()) - max(delta.values()))


def compare(prior, rows, second):
    runs = {role: [t for i in (0, 1) for t in play(prior, rows, second, i, role)]
            for role in learner.ROLES}
    summary = {}
    for role, turns in runs.items():
        entry = totals(turns)
        if second == 'alternative':
            for signal in ('issued', 'measured'):
                entry[signal] = {k: mean(t['arm'][signal][k] for t in turns)
                                 for k in ('turns', 'jerk_speed', 'travel')}
        orders = {}
        for i, name in enumerate(SESSIONS):
            order = [t for t in turns if t['order'] == i]
            orders[name] = totals(order)
            blocks = []
            for block in range(3):
                section = [t for t in order if t['phase'] == block]
                blocks.append(dict(totals(section), first=section[0]['legal'],
                                   early=sum(t['legal'] for t in section[:5])))
            orders[name]['blocks'] = blocks
        summary[role] = dict(entry, orders=orders, conditional_minus_role=contrast(runs['conditional'], turns))
    audit = []
    for row in rows:
        for i, name in enumerate(SESSIONS):
            arms = [row[name]['arms'][k] for k in ('original', second)]
            perfect = arms[prior.choice(i)]
            audit.append((perfect['legal'], all(perfect['wins']),
                          any(a['legal'] for a in arms), any(all(a['wins']) for a in arms)))
    ceilings = dict(zip(('known', 'known_stable', 'best', 'best_stable'), map(sum, zip(*audit))))
    trace = {'keys': [[t['order'], t['id'], t['leg']] for t in runs['conditional']]}
    for role, turns in runs.items():
        fields = ('action', 'legal', 'stable')
        if role in learner.FILTERS:
            fields += ('before', 'posterior')
        trace[role] = {k: [t[k] for t in turns] for k in fields}
    return dict(roles=summary, ceilings=ceilings, trace=trace)


def lesson(prior, openings, second):
    """Balanced audit with a forced source movement. No carry between pairs."""
    records = []
    for source, target in zip(openings, openings[1:]):
        for mode, session in enumerate(SESSIONS):
            for action, name in enumerate(('original', second)):
                win = source[session]['arms'][name]['legal']
                entry = dict(source=source['id'], target=target['id'], mode=mode,
                             action=action, win=win)
                for role in AUDITS:
                    agent = learner.Memory(prior, role)
                    p = agent.observe(source['key'], action, win)
                    choice = agent.choose()
                    arm = target[session]['arms'][second if choice else 'original']
                    entry[role] = dict(p=p, choice=choice, legal=arm['legal'], stable=all(arm['wins']))
                records.append(entry)

    def report(group):
        summary = {}
        for role in AUDITS:
            summary[role] = dict(
                n=len(group), brier=mean((r[role]['p']-r['mode'])**2 for r in group),
                legal=sum(r[role]['legal'] for r in group),
                stable=sum(r[role]['stable'] for r in group),
                changes=sum(r[role]['choice'] != r['conditional']['choice'] for r in group),
                gained=sum(r['conditional']['legal'] and not r[role]['legal'] for r in group),
                lost=sum(r[role]['legal'] and not r['conditional']['legal'] for r in group))
        return summary

    return dict(pooled=report(records), wins=report([r for r in records if r['win']]),
                faults=report([r for r in records if not r['win']]), trace=records)


def gates(results):
    full = results['alternative']['all']['roles']
    openings = results['alternative']['openings']['roles']
    transfer = results['expanded']['all']['roles']
    pairs = results['alternative']['lesson']['pooled']
    c, g = full['conditional'], full['global']
    return dict(
        trimmed=all(v['conditional_minus_role']['trimmed'] > 0 for k,v in full.items() if k != 'conditional'),
        orders=all(c['orders'][k]['legal'] >= g['orders'][k]['legal'] for k in SESSIONS),
        stable=c['stable'] >= g['stable'],
        openings=openings['conditional']['legal'] >= openings['global']['legal'],
        transfer=transfer['conditional']['legal'] >= transfer['global']['legal'],
        brier=pairs['conditional']['brier'] < pairs['global']['brier'],
        savings=pairs['conditional']['legal'] > pairs['global']['legal'],
        motion=all(c[s][k] <= 1.1*full['original'][s][k] for s in ('issued', 'measured')
                   for k in ('turns', 'jerk_speed')))


def evaluate(prior, rows):
    openings = [r for r in rows if r['leg'] == 0]
    results = dict(value=prior.value.tolist(), practice=len(prior.cues), test=len(rows))
    for second in ('alternative', 'expanded'):
        results[second] = dict(all=compare(prior, rows, second),
                               openings=compare(prior, openings, second),
                               lesson=lesson(prior, openings, second))
    results['gates'] = gates(results)
    results['decision'] = 'interactive_test' if all(results['gates'].values()) else 'stop'
    return results


def score():
    return evaluate(*split(load()))


def main():
    result = score()
    files = [*PINS, Path(learner.__file__), Path(__file__)]
    result['pins'] = {str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}
    result['cpu'] = process_time()
    with (ROOT/'results.json').open('x') as f:
        json.dump(result, f, allow_nan=False, separators=(',', ':'))
        f.write('\n')
    print(result['decision'], result['gates'], result['cpu'])


if __name__ == '__main__':
    main()
