"""CL917. Matched action effects, never combined as hypothetical streaks."""
from pathlib import Path
from time import process_time

from . import stroke_attribution as job
from .stroke_attribution import ROOT, ROLES, worker, load, digest


def summarize(rows):
    n = len(rows)
    effects = {}
    for j, name in enumerate(ROLES):
        def contrast(stable):
            wins = [[all(w[i] for w in r['wins'][:3 if stable else 1]) for i in (0, j)] for r in rows]
            return dict(legal=sum(b for a, b in wins), saved=sum(b and not a for a, b in wins),
                        lost=sum(a and not b for a, b in wins))
        effects[name] = dict(contact=sum(r['contact'][j] for r in rows),
                             nominal=contrast(False), stable=contrast(True))
    faults = [r for r in rows if r['length'] > 4 and not r['wins'][0][0]]
    opt = [r['wins'][0][len(ROLES):] for r in faults]
    assert all(len(x) == len(job.OFFSETS) for x in opt)
    return dict(n=n, effects=effects, long_faults=len(faults), recoverable=sum(map(any, opt)),
                by_offset=list(map(sum, zip(*opt))))


def panel(rows):
    groups = dict(all=rows, long=[r for r in rows if r['length'] > 4],
        short_history=[r for r in rows if r['length'] <= 4],
        low=[r for r in rows if r['f'][1] < 1. and r['f'][5] < -.7],
        high=[r for r in rows if r['f'][1] > 1.25], opening=[r for r in rows if r['leg'] == 0],
        short_game=[r for r in rows if r['total'] <= 2])
    return {k: summarize(v) for k, v in groups.items()}


def main():
    start = process_time()
    files = {Path(__file__), Path(job.__file__)}
    cpu = 0.
    rows = []
    for slot in range(4):
        cpu += load(ROOT/f'cuts-{slot}.json', files)['cpu']
        data = load(ROOT/f'case-{slot}.json.gz', files)
        cpu += data['cpu']
        rows.extend(data['rows'])
    assert len(rows) == len({(r['id'], r['leg']) for r in rows}) == 320
    for r in rows:
        assert r['wins'][0][0] == (r['leg'] < r['total'])
        if r['length'] > 4:
            assert all(w[0] == w[1] for w in r['wins'])
    panels = {k: panel([r for r in rows if r['game']//24 == i]) for i, k in enumerate(('909', '914'))}
    optics = motion = True
    for name, groups in panels.items():
        for k, d in groups.items():
            print(name, k, d['n'], d['recoverable'], d['long_faults'],
                  [(v['nominal']['legal'], v['nominal']['saved'], v['nominal']['lost'], v['stable']['legal'])
                   for v in d['effects'].values()])
        d = groups['long']
        later = d['effects']['later']['nominal']
        optics &= 2*later['saved'] >= d['long_faults'] and later['saved'] > later['lost']
        motion &= 2*d['recoverable'] >= d['long_faults']
    worker._write(ROOT/'results.json', dict(panels=panels, optics=optics, motion=motion,
        cpu=cpu+process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    main()
