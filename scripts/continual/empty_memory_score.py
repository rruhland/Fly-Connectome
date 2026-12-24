"""CL901. Paired visual grants. No conditioning on detection success."""
from pathlib import Path
import json

from .empty_memory_trials import audit, ROOT, KINDS, ROLES


def score(rows, field):
    results = {}
    for role in ROLES:
        d = dict(counts={}, timely=[], early=[], false=[], substitutions=[])
        for kind in KINDS:
            group = [r for r in rows if r['kind']==kind]
            hits = []
            for r in group:
                record = r['roles'][role]
                t = record[field]
                if t is None:
                    continue
                assert t == record['at']
                key = f"{r['seed']}-{kind}"
                hits.append(key)
                if r['deadline'] is None:
                    d['substitutions' if kind in ('near','swap30') else 'false'].append(key)
                elif t < 0:
                    d['early'].append(key)
                elif t < r['deadline']:
                    d['timely'].append(key)
            d['counts'][kind] = len(hits)
        results[role] = d
    a, b = results['same'], results['original']
    lost = sorted(set(b['timely'])-set(a['timely']))
    gains = sorted(set(a['timely'])-set(b['timely']))
    new = sorted(set(a['substitutions'])-set(b['substitutions']))
    passed = (len(a['timely']) > max(len(b['timely']), len(results['other']['timely']))
              and len(lost)<=1 and not (a['early'] or a['false'] or new))
    return dict(results=results, lost=lost, gained=gains, new=new, passed=passed)


def diagnose(files):
    games = audit.load(ROOT.parent/'cl898_active_ready/games-1.json.gz', files)['rows']
    rows = []
    for r in games:
        if r['level'] is None:
            continue
        evidence = [x for x in r['detections'] if x['gate']['evidence'] and x['gate']['read']<=.3]
        assert evidence and all(x['ball'] and x['wrist']['ball'] for x in evidence)
        rows.append(dict(seed=r['seed'], role=r['role'], candidates=len(evidence),
                         missing_left=sum(d['gate']['shifts'][0] is None for d in evidence),
                         broken=sum(any(q['broken'] for q in d['gate']['continuity']) for d in evidence)))
    return rows


def report():
    files={Path(__file__)}
    parts=[audit.load(ROOT/f'views-{i}.json.gz', files) for i in range(4)]
    rows=[r for d in parts for r in d['rows']]
    assert len(rows)==84 and {(r['seed'],r['kind']) for r in rows} == {
        (i,k) for i in range(90101,90113) for k in KINDS}
    out = {f:score(rows, f) for f in ('at','checked')}
    for field, arm in out.items():
        for role, d in arm['results'].items():
            print(field, role, d['counts'], 'timely', len(d['timely']), 'early', len(d['early']))
        print('lost',arm['lost'],'gained',arm['gained'],'new',arm['new'])
    out.update(room=diagnose(files),cpu=sum(d['cpu'] for d in parts),
               pins={str(p.resolve().relative_to(Path.cwd())):audit.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(out, allow_nan=False)+'\n')


if __name__=='__main__':
    report()
