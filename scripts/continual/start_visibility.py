"""CL1077. Diagnose recorded camera evidence without creating release permissions."""
from collections import Counter
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time

ROOT = Path('artifacts/cl1077_start_visibility')


def inspect(row):
    frames = [d['gate'] for d in row['detections']]
    candidates = [g for g in frames if g['evidence']]
    paired = [g for g in candidates if all(s is not None for s in g['shifts'])]
    seen = [sum(g['shifts'][j] is not None for g in candidates) for j in range(2)]
    first = next((g['read'] for g in frames if g['verified']),None)
    sent = next((t['obs']['now'] for t in row['trace'] if t['obs']['allowed']),None)
    assert first==sent
    if first is not None:
        stage = 'started'
    else:
        assert all(t['issued']==row['prefix']['origin'] for t in row['trace'])
        if not candidates:
            stage = 'no_descent_evidence'
        elif not paired:
            stage = 'missing_flank'
        elif not any(g['allowed'] for g in frames):
            stage = 'clearance'
        else:
            stage = 'after_clearance'
    cleared = next((g['continuity'] for g in frames if g['allowed']),None)
    return dict(clearance_tracks=cleared,seed=row['seed'],held=row['level'] is None,stage=stage,first=first,
                candidates=len(candidates),paired=len(paired),seen=seen,
                first_missing=[j for j,v in enumerate(candidates[0]['shifts']) if v is None] if candidates else [])


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    result = {}
    for n,roles in [(1052,['nearest']),(1072,['carry']),(1074,['slow','mixed','fast','rigid'])]:
        root = next(Path('artifacts').glob(f'cl{n}_*'))
        files.add(root/'results.json')
        records = []
        for i in range(4):
            path = root/f'part-{i}.json.gz'
            files.add(path)
            with gzip.open(path) as stream:
                records.extend(json.load(stream))
        for role in roles:
            rows = [inspect(r) for r in records if r['role']==role]
            assert len(rows)==len({r['seed'] for r in rows})==(44 if n==1052 else 36)
            stages = dict(Counter(r['stage'] for r in rows if not r['held']))
            held = dict(Counter(r['stage'] for r in rows if r['held']))
            result[role] = dict(stages=stages,held=held,rows=rows)
            print(role,stages,held,[r['seen'] for r in rows if not r['held'] and r['stage']!='started'])
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files}
    d = dict(results=result,pins=pins,cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
