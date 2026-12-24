"""CL926. Hold the later flight estimate fixed and vary when travel begins."""
from pathlib import Path
from time import process_time

import numpy as np

from . import early_reach as model, inward_evidence as intermediate
from .early_reach import prior, load, digest, worker, engine

ROOT = Path('artifacts/cl926_preparation_time')
EVENTS = ('cue', 'intermediate', 'first', 'credit')


def events(game, leg):
    obs = game['points'][0]['obs']
    tick = game['requests'][leg]['tick']
    previous = game['requests'][leg-1]['tick']
    credit = next(k for k in range(previous+1, tick+1) if obs[k][0])
    first = next(k for k in range(credit, tick+1) if obs[k][1] and obs[k][1][4] < -.85)
    at, _ = intermediate.read((obs[k][1], k == tick) for k in range(credit, tick+1))
    assert credit <= first <= credit+at <= tick
    return [(tick-t, np.array(obs[t][3])) for t in (tick, credit+at, first, credit)]


def summarize(rows):
    result = {}
    for k in EVENTS:
        def gained(r):
            return bool(r[k]['feasible'] and not r['cue']['feasible'])
        result[k] = dict(lead=float(np.median([r[k]['lead'] for r in rows])),
                         feasible=sum(bool(r[k]['feasible']) for r in rows),
                         lost_added=sum(gained(r) and not r['won'] for r in rows),
                         won_added=sum(gained(r) and r['won'] for r in rows),
                         recovered=sum(gained(r) and r['opened'] for r in rows))
    return result


def main():
    from scripts.experimental import tt1065_rotary_transfer as optical
    start = process_time()
    files = {ROOT/'PROTOCOL.md', Path(__file__), Path(model.__file__), Path(intermediate.__file__)}
    d = load(model.ROOT/'results.json', files)
    panels = [load(p, files)['games'] for p in prior.states.PANELS]
    limits = engine.motor.Motor(False).limits[:, :5]
    arm, shift = optical.Arm(), engine.load_shift()
    rows = []
    records = iter(d['rows'])
    for slot in range(4):
        batch = load(prior.ROOT/f'case-{slot}.json.gz', files)
        for r in batch['rows']:
            entry = next(records)
            j = r['leg']
            assert (r['id'], j) == (entry['id'], entry['leg'])
            if not j:
                assert entry['won']
                continue
            game = panels[r['game']//24][r['game']%24]
            assert game['points'][0]['card']['id'] == r['id']
            item = dict(id=r['id'], leg=j, won=entry['won'], opened=bool(not entry['won']
                        and not entry['wide']['feasible'] and entry['free']['feasible']))
            for name, (lead, ref) in zip(EVENTS, events(game, j), strict=True):
                f = np.array(r['f'])
                f[2] += lead/60.
                result = model.solve(arm, shift, ref, np.array(batch['cap']), f, limits, 'wide')
                if name == 'cue':
                    assert result == entry['wide']
                item[name] = dict(lead=lead, **result)
            rows.append(item)
    assert next(records, None) is None and len(rows) == 65
    report = summarize(rows)
    print(report)
    worker._write(ROOT/'results.json', dict(rows=rows, report=report, cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    main()
