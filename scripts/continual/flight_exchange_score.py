"""CL1557. Cross histories and material responses. Strict pre-expiry counts."""
import gzip
import json
from pathlib import Path

from .flight_exchange import ROOT, PANELS, PLAYERS, active, job, law, store

HEIGHTS = (35, 40, 45, 50, 55)


def run(contacts, end, height=45):
    n = 0
    for speed, rise, _, time, *_ in contacts[1:]:
        if speed <= .05 or rise < height/1000 or not 0 < time < end:
            break
        n += 1
    return n


def summarize(rows, response):
    runs, ordinary, stationary, passive, sensitivity = [], [], [], [], []
    for r in rows:
        item = r['records'][response]
        a, b = item['impacts'], item['stationary']
        end = r['deadline']
        hits = [run(z, end) for z in (a, b)]
        count = [sum(0 < x[3] < end for x in z) for z in (a, b)]
        assert hits == item['hits'] and count == item['ordinary']
        runs.append(hits[0])
        passive.append(hits[1])
        ordinary.append(count[0])
        stationary.append(count[1])
        sensitivity.append([run(a, end, h) for h in HEIGHTS])
    return dict(hits=sum(runs), opens=sum(x >= 1 for x in runs), pairs=sum(x >= 2 for x in runs),
                triples=sum(x >= 3 for x in runs), runs=runs, stationary=sum(stationary),
                passive=sum(passive), ordinary=sum(ordinary), first=sum(runs[::6]), last=sum(runs[5::6]),
                thresholds=list(map(sum, zip(*sensitivity, strict=True))))


def changes(seeds, a, b):
    return {str(seed): [x, y] for seed, x, y in zip(seeds, a['runs'], b['runs'], strict=True) if x != y}


def score(rows, panels):
    out, contrasts = {}, {}
    seeds = [active.FIRST + 9*g + i for g in range(4) for i in range(6)]
    assert len(rows) == 4 * len(seeds)
    for player in PLAYERS:
        cell = out[player] = {}
        for history in PANELS:
            batch = [r for r in rows if r['history'] == history and r['player'] == player]
            assert [r['seed'] for r in batch] == seeds
            play = [a for a in panels[history]['rows'] if a['level'] is not None]
            for r, a in zip(batch, play, strict=True):
                item = r['records'][history]
                assert a['seed'] == r['seed'] and a['offer'] == r['offer']
                assert a[player]['active'] == (r['start'] is not None)
                assert item['hits'][0] == a[player]['hits'] and item['ordinary'][0] == a[player]['ordinary']
            cell[history] = {name: summarize(batch, name) for name in law.LAWS}
            for key in ('runs', 'ordinary', 'hits', 'pairs', 'triples', 'thresholds'):
                assert cell[history][history][key] == panels[history]['stats'][player][key], key
        contrasts[player] = dict(
            history={name: changes(seeds, cell['constant'][name], cell['both'][name]) for name in PANELS},
            contact={hist: changes(seeds, cell[hist]['constant'], cell[hist]['both']) for hist in PANELS})
    return dict(cells=out, changes=contrasts, seeds=seeds, heights=HEIGHTS,
                error=max(r['error'] for r in rows), measured=max(r['measured'] for r in rows))


def main():
    src = active.ROOT / 'results.json'
    files = [src, Path(__file__)]
    rows, cpu = [], 0.
    for g in range(4):
        p = ROOT / f'part-{g}.json.gz'
        files.append(p)
        batch = json.loads(gzip.decompress(p.read_bytes()))
        for source, digest in batch['pins'].items():
            assert job.base.digest(source) == digest
            files.append(Path(source))
        rows.extend(batch['rows'])
        cpu += batch['cpu']
    result = score(rows, json.loads(src.read_bytes())['panels'])
    print(result['changes'])
    result.update(pins=store.pins(files), generation=cpu, audit=job.base.cpu())
    with (ROOT / 'results.json').open('x') as out:
        json.dump(result, out, allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()
