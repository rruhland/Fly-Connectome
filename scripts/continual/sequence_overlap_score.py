"""CL1363. Grade familiar three-command and response sequences."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import sequence_overlap as audit, span_motor as run, coast_play as prior

ROOT = Path('artifacts/cl1363_sequence_overlap')
logs = audit.recordings.logs


def summarize(rows,fields):
    return {k:{j:sum(r[k][j] for r in rows) for j in rows[0][k]} for k in fields}


def profile(folder,bank,files):
    rows = []
    for g in range(4):
        p = folder/f'part-{g}.json.gz'
        files.add(p)
        with gzip.open(p) as f:
            group = json.load(f)
        for r in group[:8]:
            trace = r['trace']
            issued = np.array(r['prefix']['origin'][1:4])
            keep = [i for i,t in enumerate(trace) if t['started'] and not t['stopped']]
            if not keep:
                continue
            assert keep==list(range(keep[0],keep[-1]+1))
            trace = trace[keep[0]:keep[-1]+2]
            tape = [(j*1000/30,np.subtract(t['issued'][1:4],issued),t['encoder']) for j,t in enumerate(trace)]
            x,t = audit.windows(tape)
            m = audit.compare(x,bank)
            inside = np.array([bool(v['choice'] and v['choice']['alpha'] is not None) for v in trace])[t]
            rows.append(dict(id=r['seed'],all=audit.count(m),opening=audit.count(m[t<6]),
                             later=audit.count(m[t>=6]),motor=audit.count(m[inside]),fallback=audit.count(m[~inside])))
    return rows


def main():
    start = process_time()
    src = run.ROOT/'results.json'
    ref = json.loads(src.read_text())
    files = {src,Path(__file__),Path(audit.__file__),Path(audit.recordings.__file__),ROOT/'PROTOCOL.md',
             *map(Path,ref['pins'])}
    raw = logs.recorded()
    records = list(logs.read(StringIO(raw)))
    bank = np.vstack([audit.windows(t)[0] for _,t in records])
    groups = dict(desk=list(audit.review(records,records)))
    for name,folder in [('base',prior.ROOT/'base'),('follow',run.panel.ROOT/'initial'),
                        ('practice',run.ROOT/'practice'),('removed',run.ROOT/'removed')]:
        groups[name] = profile(folder,bank,files)
        assert len(groups[name])==32-ref['statistics'][name]['all']['misses']
    stats = {k:summarize(v,[j for j in v[0] if j!='id']) for k,v in groups.items()}
    for k,s in stats.items():
        print(k,s['all'],s['opening'],s.get('motor'))
    d = dict(stats=stats,groups=groups,source=logs.SOURCE,digest=sha256(raw.encode()).hexdigest(),
             cpu=process_time()-start,pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
                                           for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
