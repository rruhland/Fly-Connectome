"""Score every CL737 fork grouped by shared launch, with commands and clock checks."""
from hashlib import sha256
import json
import numpy as np
from .crossing_room import ROOT, ROLES, TICK, LIMIT, old, play, start


def streak(row, length):
    return row['active'][1:1+length] == [True]*length


def median(xs):
    values = [x for x in xs if x is not None]
    return float(np.median(values)) if values else None


def contrast(rows, refs, length):
    change = [int(streak(r, length))-int(streak(b, length))
              for r, b in zip(rows, refs, strict=True)]
    by_seed = [sum(c for c, r in zip(change, rows, strict=True) if r['seed'] == s)
               for s in range(73601, 73609)]
    return dict(count=sum(streak(r, length) for r in rows), wins=change.count(1),
                losses=change.count(-1), by_seed=by_seed, trimmed=sum(change)-max(by_seed))


def summarize(rows, refs):
    def hit(j):
        subset = [r for r in rows if len(r['contacts'])>j]
        return dict(n=len(subset), active=sum(r['active'][j] for r in subset),
                    medians=[median(r['contacts'][j][i] for r in subset) for i in range(4)],
                    abs_shaft=median(abs(r['shaft'][j]) for r in subset),
                    abs_pitch=median(abs(r['pitch'][j]) for r in subset))
    return dict(n=len(rows), changed=sum(r['changed'] is not None for r in rows),
                lead=median(r['lead'] for r in rows), ready=sum(r['ready'] for r in rows),
                second=contrast(rows, refs, 1), pair=contrast(rows, refs, 2),
                triple=contrast(rows, refs, 3), hits=[hit(j) for j in (1, 2, 3)],
                motion={a:{k:median(r[a][k] for r in rows)
                           for k in ('reversals','speed','jerk_per_speed','path_deg','concurrent')}
                        for a in ('actual','target')})


def load():
    hashes, groups = {}, {k:[] for k in ROLES}
    for i in range(4):
        a, b = [p/f'part-{i}.json.gz' for p in (old.ROOT, ROOT)]
        for path in (a,b):
            hashes[str(path)] = sha256(path.read_bytes()).hexdigest()
        rows = iter(play.read(b))
        for row in play.read(a):
            if row['role'] != 'early':
                continue
            trace = row['trace']
            orig = np.array([r['issued'] for r in trace])
            for k in ROLES:
                r = next(rows)
                assert r['role'] == k and all(r[f] == row[f] for f in ('seed','sign','mode','flex','swap'))
                cmd = np.array(r['commands'])
                delta = np.diff(cmd, axis=0, prepend=0.)
                assert abs(delta).max() <= 8*TICK and abs(cmd).max() <= LIMIT
                assert not np.any(cmd%TICK)
                assert np.array_equal(orig[:, [0,4]], cmd[:, [0,4]])
                for j,t in enumerate(trace):
                    if not t['started'] or t['stopped']:
                        assert not delta[j].any()
                onset = start(row, k)
                assert np.array_equal(orig[:onset], cmd[:onset])
                if k == 'original':
                    assert r['changed'] is None and len(r['contacts']) == len(row['contacts'])
                    assert [h[3] for h in r['contacts']] == [h['time'] for h in row['contacts']]
                groups[k].append(r)
        assert next(rows, None) is None
    for rows in groups.values():
        assert sorted((r['seed'], r['flex'], r['sign']) for r in rows) == [
            (s,f,d) for s in range(73601,73609) for f in (False,True) for d in (-1,0,1)]
    return groups, hashes


def main():
    groups, hashes = load()
    scores = {}
    for name, flex in [('all',None),('rigid',False),('flexible',True)]:
        g = {k:[r for r in rows if flex is None or r['flex']==flex] for k,rows in groups.items()}
        scores[name] = {k:summarize(rows,g['original']) for k,rows in g.items()}
    f = scores['flexible']
    gains = f['cue']['triple']['by_seed']
    gate = (sum(gains) >= 4 and sum(x > 0 for x in gains) >= 2 and
            not scores['all']['cue']['second']['losses'] and
            f['cue']['triple']['count'] > f['speed']['triple']['count'])
    for k, s in scores['all'].items():
        print(k, s['pair'], s['triple'], round(s['lead'] or 0), s['ready'])
        print(' motion', s['motion']['actual'])
        print(' hits', [[r['n'], *[round(x,1) for x in r['medians'][:3]], round(r['abs_pitch'],2),
                         round(r['abs_shaft'],1)] for r in s['hits']])
        print(' flex', f[k]['triple'])
    print('Gate', gate)
    (ROOT/'results.json').write_text(json.dumps(dict(gate=gate, scores=scores, hashes=hashes),
                                                indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
