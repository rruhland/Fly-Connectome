"""CL1790. Independently repeat published command tapes with a separate native court."""
from contextlib import contextmanager, ExitStack
from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
import resource
import sys
from time import process_time, sleep
from unittest.mock import patch

STUDY = Path('artifacts/cl1790_fresh_effort')
ROOT = STUDY/'witness'
PLAN = ROOT/'PROTOCOL.md'
AMENDMENT = ROOT/'AMENDMENT.md'
REVISION = '844937e8f44aabcbeaabbec2aee856fc6083fafaf5670cc68412c3eee87be78f'
LOCK = 'de5cd07eb94b292a20d4e530ee6e55f8d5355639796bce46eb168a23855d7c72'
JOURNAL = ROOT/'court.json'
BUDGET = 1050.
ROLES = ('update', 'original', 'fixed')
DECK = 'artifacts/tt2433_cl1790_roster/allocation.json'


def roster():
    return {str(STUDY/f'{role}-{i}.json.gz'): (role, i) for i in range(24) for role in ROLES}


def cpu():
    kids = resource.getrusage(resource.RUSAGE_CHILDREN)
    return process_time()+kids.ru_utime+kids.ru_stime


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def fingerprint(value):
    return sha256(canonical(value)).hexdigest()


def evidence(game):
    """Exclude only policy-private bookkeeping and wall-clock measurements."""
    public = {k: x for k, x in game.items() if k not in ('points', 'requests', 'history')}
    public['points'] = [{k: v for k, v in p.items() if k != 'times'} for p in game['points']]
    return canonical(public)


def inspect(game, ready):
    """Index by instructions. A different observed transcript must never share a proof."""
    assert game['complete'] is True and game['points']
    commands = []
    controls = 0
    for i, p in enumerate(game['points']):
        n = len(p['actions'])
        assert p['point_index'] == i and n == len(p['obs']) and n > 0
        assert all(len(x) == 4 and len(x[2]) == 5 for x in p['obs'])
        assert all(len(u) == 6 and u[5] == 0 and max(map(abs, u)) <= .8 for u in p['actions'])
        commands.append((p['card'], p['shot'], p['actions']))
        controls += n
    assert game['points'][-1]['reason'] == 'arm_fault'
    return dict(key=fingerprint([ready, commands]), transcript=sha256(evidence(game)).hexdigest(),
                steps=controls, points=len(commands))


def load(path):
    raw = Path(path).read_bytes()
    data = json.loads(gzip.decompress(raw))
    assert (data['role'], data['i']) == roster()[str(path)]
    assert data['deck'] == DECK and data['pins']
    game, ready = data['game'], data['ready']
    entry = inspect(game, ready)
    entry['source'] = sha256(raw).hexdigest()
    return game, ready, entry


def compact(records):
    fields = ('steps', 'count', 'contacts', 'events', 'placements')
    return [{k: proof[k] for k in fields} for proof in records]


def check_points(game, proofs):
    """Cross-check a saved proof without needing the simulator to be installed."""
    opening = 0
    for i, (p, proof) in enumerate(zip(game['points'], proofs, strict=True)):
        count = proof['count']
        assert proof['steps'] == len(p['actions']) == len(p['obs'])
        assert proof['contacts'] == sum(e['kind'] == 'contact' for e in p['events'])
        assert proof['events'] == fingerprint(p['events'])
        assert proof['placements'] == fingerprint(p['placements'])
        awards = [e for e in p['events'] if e['kind'] == 'legal_return']
        assert [e['side'] for e in awards] == [(-1)**j for j in range(len(awards))]
        assert len(awards)//2 == p['offers']
        earned = awards[2::2]
        assert p['counted_times'] == [e['time'] for e in earned]
        assert opening == p['opening_count'] == count['opening']
        opening += len(earned)
        assert opening == p['closing_count'] == count['closing']
        assert count['reason'] == p['reason']
        final = i+1 == len(proofs)
        assert count['own_received_fault'] == final and not count['unresolved']
        if final:
            assert p['terminal']['winner'] == -1 and p['offers'] > 0
    assert opening == game['returns']


def duplicate(example, candidate):
    assert evidence(example) == evidence(candidate), 'Observed evidence differs on identical instructions'


def save(document):
    # A killed worker can leave a .part. The prior complete JSON remains the resumable prefix.
    temp = JOURNAL.with_suffix('.part')
    temp.write_text(json.dumps(document, indent=2, allow_nan=False)+'\n')
    temp.replace(JOURNAL)


def validate(document, complete=True):
    assert digest(AMENDMENT) == REVISION and digest(PLAN) == LOCK
    assert document['pins'][str(PLAN)] == LOCK
    assert all(digest(p) == h for p, h in document['pins'].items())
    entries, verified = document['entries'], document['verified']
    assert set(entries) <= set(roster())
    if complete:
        assert set(entries) == set(roster()) and document['complete']
    assert set(verified) == {r['key'] for r in entries.values()}
    ready = None
    for path, stored in entries.items():
        game, state, entry = load(path)
        assert stored == entry
        if ready is None:
            ready = state
        assert state == ready and fingerprint(state) == document['ready']
        witness = verified[entry['key']]
        source = witness['source']
        assert entries[source]['key'] == entry['key']
        assert witness['input_sha256'] == entries[source]['source']
        assert witness['transcript'] == entry['transcript']
        assert source in entries and entry['steps'] == sum(r['steps'] for r in witness['points'])
        if source != path:
            duplicate(load(source)[0], game)
        check_points(game, witness['points'])
    return ready


def totals(document):
    entries, proofs = document['entries'], document['verified']
    points = [r for record in proofs.values() for r in record['points']]
    return dict(files=len(entries), games=len(proofs), points=len(points),
                aliases=len(entries)-len(proofs), steps=sum(p['steps'] for p in points),
                contacts=sum(p['contacts'] for p in points), represented=sum(r['steps'] for r in entries.values()))


@contextmanager
def court(ready, used, budget):
    from scripts.experimental import tt1188_switch_witness as witness, tt2260_low_after_high as far
    from . import intercept_games as study, grip_play_replay as verify

    stock = study.game.game.cap.opening
    stand = stock.live.base.stand
    modules = (witness, witness.W, witness.N, witness.G.S.C.speed, far, study, study.game.game,
               verify, stand, stock)
    files = {Path(__file__), PLAN, AMENDMENT, *(Path(module.__file__) for module in modules)}
    pins = {str(p.resolve().relative_to(Path.cwd())): digest(p) for p in sorted(files)}
    with (stand.arena_context(), witness.G.S.C.speed.fast_court(),
          witness.W.court(ready) as (arena, _), patch.object(witness.N, 'S', far),
          witness.N.course(arena), witness.G.S.C.NEAR.local.partner.enabled([])):
        stock.geometry(arena.model, 'stock')
        arena.max_steps = 1000000
        execute = arena.exchange

        def bounded(*args, **kwargs):
            if used+cpu() >= budget-3:
                raise TimeoutError('CPU allowance exhausted during replay')
            return execute(*args, **kwargs)

        with patch.object(arena, 'exchange', bounded):
            yield pins, lambda game: compact(verify.repeat(witness, arena, game))


def add(document, path, game, entry, replay):
    assert path not in document['entries']
    verified = document['verified']
    key = entry['key']
    if key in verified:
        record = verified[key]
        prior, _, original = load(record['source'])
        assert original == document['entries'][record['source']]
        duplicate(prior, game)
        check_points(game, record['points'])
    else:
        proofs = replay(game)
        check_points(game, proofs)
        verified[key] = dict(source=path, input_sha256=entry['source'],
                             transcript=entry['transcript'], points=proofs)
    document['entries'][path] = entry


def watch(budget=BUDGET):
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    assert digest(AMENDMENT) == REVISION and digest(PLAN) == LOCK and len(os.sched_getaffinity(0)) == 1
    document = dict(complete=False, entries={}, verified={}, cpu=0.)
    if JOURNAL.exists():
        document = json.loads(JOURNAL.read_bytes())
        validate(document, complete=document['complete'])
        if document['complete']:
            return
    used = document['cpu']
    remaining = [p for p in roster() if p not in document['entries']]
    with ExitStack() as stack:
        replay = None
        while remaining:
            if used+cpu() >= budget-3:
                raise TimeoutError('CPU allowance exhausted between games')
            path = next((p for p in remaining if Path(p).is_file()), None)
            if path is None:
                sleep(2.)
                continue
            game, ready, entry = load(path)
            assert fingerprint(ready) == document.setdefault('ready', fingerprint(ready))
            if replay is None:
                pins, replay = stack.enter_context(court(ready, used, budget))
                assert pins == document.setdefault('pins', pins)
            add(document, path, game, entry, replay)
            remaining.remove(path)
            document['cpu'] = used+cpu()
            save(document)
            print('Matched files', len(document['entries']), 'CPU', round(document['cpu'], 2), flush=True)
    validate(document, complete=False)
    document.update(complete=True, totals=totals(document), cpu=used+cpu())
    save(document)


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    watch()
