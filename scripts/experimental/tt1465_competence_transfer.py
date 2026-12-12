"""Exact expected returns for a partial-feedback selector on signed stroke pairs."""
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import tt1420_stroke_pairs as pairs

ROOT = Path('artifacts/tt1465_competence_transfer')
OUTPUT = ROOT / 'summary.json'
OLD, BLOCK = 0, 1


def load():
    practice, test, pins = pairs.load()
    test = [r for r in test if pairs.eligible(r.onset)]

    def read(path, expected=None):
        path = Path(path)
        pins[str(path)] = sha256(path.read_bytes()).hexdigest()
        if expected:
            assert pins[str(path)] == expected
        with (gzip.open if path.suffix == '.gz' else open)(path, 'rt') as f:
            return json.load(f)

    plan = read('artifacts/tt1402_prior_memory/protocol.json')
    starts = read(pairs.STARTS / 'summary.json', plan['pins'][str(pairs.STARTS / 'summary.json')])['rows']
    mixed = read('artifacts/tt1401_mixed_audit/summary.json',
                 plan['pins']['artifacts/tt1401_mixed_audit/summary.json'])
    for match in mixed['rows']:
        first = match['first']
        if not first:
            continue
        assert first['same'] and first['offset'] == 0 and first['block']
        paths = [f'artifacts/{base}-{match["i"]:02}.json.gz'
                 for base in ('tt1366_spin_games/prior', 'tt1400_mixed_block/fixed')]
        old, new = [read(f, mixed['pins'][f]) for f in paths]
        launch = old['points'][first['j']]['card']['id']
        common = {k: first[k] for k in ('j', 'k', 'same', 'prior', 'fixed')}
        windows = list(pairs.common_windows(paths[0], launch, old, new, common))
        test.append(windows[-1])
    assert len(test) == len({r.launch for r in test}) == 14
    held = {r.launch for r in test}
    # A TT1397 replacement point can have a different card than its initial assignment.
    actual = [read(r.receipt)['points'][r.point]['card']['id'] for r in test]
    held.update(actual)
    keep = [r.launch not in held for r in practice]
    train = [r for r, ok in zip(practice, keep, strict=True) if ok]
    actual = [r.launch for r in train] + actual

    def packet(path, j, k):
        game = read(path, plan['pins'][str(path)])
        return game['points'][j]['windows'][k]['ticks'][0]

    def key(tick):
        return tick['x'][:6] + tick['q'][:5]

    ticks = [packet(s['f'], s['j'], s['k']) for s, ok in zip(starts[7:], keep, strict=True) if ok]
    ticks += [packet(r.receipt, r.point, r.leg) for r in test]
    for tick, r in zip(ticks, train + test, strict=True):
        assert tuple(tick['x']) == r.onset and pairs.eligible(r.onset)

    # Reconstruct the early library from actual public inspections and credits.
    early_ids, library, rewards = set(), [], []
    for path in plan['training']:
        for point in read(path, plan['pins'][path])['points']:
            early_ids.add(point['card']['id'])
            for window, credit in zip(point['windows'], point['credit'], strict=True):
                tick = window['ticks'][0]
                if tick['x'] and tick['x'][4] < -.85:
                    library.append(key(tick))
                    rewards.append(credit['legal'])
    for s in starts[:7]:
        early_ids.add(s['launch'])
        library.append(key(packet(s['f'], s['j'], s['k'])))
        rewards.append(s['paid'])
    assert len(library) == 3177
    assert early_ids.isdisjoint(actual) and early_ids.isdisjoint(held)
    assert [sum(rewards[:2978]), sum(rewards[2978:-7]), sum(rewards[-7:])] == [2930, 168, 0]
    nearest = []
    for tick in ticks:
        d = np.linalg.norm((np.array(library) - key(tick)) / plan['scale'], axis=1)
        nearest.append([np.argsort(d[:size], kind='stable')[:5] for size in (3177, 3170, 2978)])
    for source in (Path(pairs.__file__), Path(__file__)):
        pins[str(source.resolve().relative_to(Path.cwd()))] = sha256(source.read_bytes()).hexdigest()
    return train, test, np.array(nearest).transpose(1, 0, 2), np.array(rewards), pins, actual


def greedy(counts):
    """Two independent Beta(2,1) arms. No directional meaning to the state."""
    a, b, c, d = counts  # prior trials, prior wins, block trials, block wins
    return int((2 + d) * (3 + a) > (2 + b) * (3 + c))


def update(counts, action, paid):
    assert isinstance(paid, bool)
    out = list(counts)
    out[2 * action] += 1
    out[2 * action + 1] += int(paid)
    return tuple(out)


def replay(train, test, states, *, carry=True, learn=True):
    """Marginalize exploration exactly. Each history reads one chosen reward."""
    beliefs = defaultdict(lambda: {(0, 0, 0, 0): 1.})
    trace = []
    for i, (state, r) in enumerate(zip(states, train + test, strict=True)):
        if i == len(train) and not carry:
            beliefs.clear()
        practice = i < len(train)
        epsilon = .5 if practice else .25
        after = defaultdict(float)
        earnings = block = 0.
        for counts, mass in beliefs[state].items():
            best = greedy(counts)
            for choice in (OLD, BLOCK):
                weight = mass * (epsilon / 2 + (1 - epsilon) * (choice == best))
                paid = r.awards[choice]
                successor = update(counts, choice, paid) if practice or learn else counts
                after[successor] += weight
                earnings += weight * paid
                block += weight * choice
        assert abs(sum(after.values()) - 1.) < 1e-10
        beliefs[state] = after
        if not practice:
            trace.append((block, earnings))
    return trace


def score(trace):
    return [sum(x[1] for x in phase) for phase in (trace[:7], trace[7:], trace)]


def report():
    train, test, indexes, labels, pins, actual = load()
    neighbors, mixed, standard = indexes

    def encode(y, nearest=neighbors):
        return (y[nearest].sum(axis=1) >= 3).tolist()

    rows = train + test
    cues = dict(competence=encode(labels), speed=[-r.onset[4] <= 4.75 for r in rows],
                pooled=[True] * len(rows), tt905=encode(labels, standard),
                tt905_tt994=encode(labels, mixed))
    results = {}
    for cue, states in cues.items():
        runs = {}
        for name, carry, learn in [('carry', True, True), ('frozen', True, False), ('cold', False, True)]:
            trace = replay(train, test, states, carry=carry, learn=learn)
            runs[name] = dict(scores=score(trace), block_probability=[x[0] for x in trace])
        # Nonlearning baselines, with and without the same assessment exploration.
        for name, eps in [('mapped', 0.), ('mapped_explore', .25)]:
            trace = []
            for known, r in zip(states[len(train):], test, strict=True):
                p = eps / 2 + (1 - eps) * (not known)
                trace.append((p, (1 - p) * r.awards[0] + p * r.awards[1]))
            runs[name] = dict(scores=score(trace), block_probability=[x[0] for x in trace])
        results[cue] = runs

    rng = np.random.default_rng(1465)
    cache = {}
    def placebo(y):
        states = tuple(encode(y))
        if states not in cache:
            cache[states] = score(replay(train, test, states))
        return cache[states]

    shuffled = [placebo(rng.permutation(labels)) for _ in range(128)]
    stratified = [placebo(np.concatenate([rng.permutation(part)
                  for part in np.split(labels, [2978, 3170])])) for _ in range(128)]
    return dict(pins=pins, rows=[dict(assignment=r.launch, launch=actual[i], receipt=r.receipt,
        awards=list(r.awards), tt905_wins=int(labels[standard[i]].sum()),
        tt905_tt994_wins=int(labels[mixed[i]].sum()),
        early_wins=int(labels[n].sum()), slow=cues['speed'][i])
        for i, (n, r) in enumerate(zip(neighbors, rows, strict=True))],
        n_train=len(train), results=results, shuffled_scores=shuffled,
        shuffled_mean=np.mean(shuffled, axis=0).tolist(), stratified_scores=stratified,
        stratified_mean=np.mean(stratified, axis=0).tolist())


if __name__ == '__main__':
    out = report()
    ROOT.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    for cue, runs in out['results'].items():
        for name, result in runs.items():
            print(cue, name, result['scores'])
    print('permuted', out['shuffled_mean'], out['stratified_mean'])
