"""CL899. Offline-only veto of support evidence on the path to a grant."""
from collections import Counter
import gzip
import json
from pathlib import Path
from time import process_time
from . import flight_lessons_score as audit, release_identity_score as former

ROOT = Path('artifacts/cl899_support_history')


def decide(detections):
    attached = []
    for d in detections:
        gate = d['gate']
        if gate['evidence']:
            if any(v is not None and v > .4*gate['departure'] for v in gate['shifts']):
                attached.append(gate['read'])
        if gate['verified']:
            return dict(granted=True, kept=not attached, history=attached, read=gate['read'])
    return dict(granted=False, kept=False, history=attached, read=None)


def summary(rows):
    return dict(n=len(rows), grants=sum(r['granted'] for r in rows), retained=sum(r['kept'] for r in rows),
                blocked=[r['seed'] for r in rows if r['granted'] and not r['kept']])


def report():
    start = process_time()
    files = {Path(__file__), Path(former.__file__), Path(audit.__file__), ROOT/'PROTOCOL.md'}
    rows = []
    def add(source, seed, kind, observations):
        rows.append(dict(source=source, seed=seed, kind=kind, **decide(observations)))
    for g in range(4):
        saved = audit.load(ROOT.parent/f'cl898_active_ready/games-{g}.json.gz', files)
        for r in saved['rows']:
            if r['role']=='broad':
                add('CL898', r['seed'], 'carry' if r['level'] is None else 'drop', r['detections'])
    path = former.ROOT/'marks.json.gz'
    files.add(path)
    archive = json.loads(gzip.decompress(path.read_bytes()))
    check = json.loads((former.ROOT/'results.json').read_text())
    assert check['hashes'][str(path)] == audit.digest(path)
    for r in archive['fresh']:
        add('CL816', r['seed'], r['kind'], r['trace'])
    for g in range(4):
        p = ROOT.parent/f'cl805_scene_vertical/reset-{g}.json.gz'
        files.add(p)
        assert check['hashes'][str(p)] == audit.digest(p)
        for r in json.loads(gzip.decompress(p.read_bytes())):
            add('CL805', r['seed'], 'carry' if r['level'] is None else 'drop', r['detections'])
    assert Counter(r['source'] for r in rows) == {'CL805':44, 'CL898':16, 'CL816':112}
    scores = {}
    for source in ('CL898', 'CL805', 'CL816'):
        panel = [r for r in rows if r['source']==source]
        scores[source] = {k:summary([r for r in panel if r['kind']==k]) for k in sorted(set(r['kind'] for r in panel))}
        print(source, scores[source])
    positives = summary([r for r in rows if r['kind'] in former.RELEASES])
    result = dict(rows=rows, scores=scores, positives=positives, cpu=process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):audit.digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(result, allow_nan=False)+'\n')


if __name__ == '__main__':
    report()
