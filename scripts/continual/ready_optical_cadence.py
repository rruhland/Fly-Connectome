"""CL1733. Reader support after deleting camera marks while preserving activation."""
import argparse
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from . import ready_optical_check_score as score
from .ready_optical_check_score import ROOT, SOURCE, tool


OUT = ROOT/'cadence.json'
SCHEDULES = {'early':(3,(0,1)), 'late':(3,(0,2)), 'alternate':(2,(0,))}


def thin(data, period, keep):
    x = deepcopy(data)
    j = max(i for i, s in enumerate(x['samples']) if s['sampled']==x['active'])
    select = [i for i in range(len(x['samples'])) if (i-j)%period in keep]
    for key in ('samples','marks'):
        x[key] = [x[key][i] for i in select]
    x['onset']['wrist'] = [x['onset']['wrist'][i] for i in select]
    stamps = {s['stamp'] for s in x['samples']}
    x['table_outlines'] = [o for o in x['table_outlines'] if o[0] in stamps]
    return x


def run():
    files = [Path(__file__), Path(score.__file__), Path(tool.__file__), ROOT/'CADENCE.md']
    rows = []
    for g in range(4):
        path = SOURCE/f'prior-{g}.json.gz'
        files.append(path)
        for row in json.loads(gzip.decompress(path.read_bytes()))[:-1]:
            record = score.convert(row)
            observations = {k:tool.inspect(thin(record,*mask)) for k,mask in SCHEDULES.items()}
            observations.update(full=tool.inspect(record), seed=row['seed'])
            rows.append(observations)
    assert len(rows)==24
    stats = {}
    for k in SCHEDULES:
        stats[k] = {}
        for v in tool.VALUES:
            pairs = [(r['full'][v], r[k][v]) for r in rows if r[k][v] is not None]
            err = [abs(a-b) for a,b in pairs]
            stats[k][v] = dict(supported=len(err), median=median(err) if err else None,
                                worst=max(err, default=None), changed_sign=sum(a*b<0 for a,b in pairs))
    pins = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files}
    return dict(stats=stats, rows=rows, pins=pins)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--record', action='store_true')
    result = run()
    raw = json.dumps(result, sort_keys=True, allow_nan=False)+'\n'
    if parser.parse_args().record:
        with OUT.open('x') as f:
            f.write(raw)
    elif OUT.read_text()!=raw:
        raise ValueError("Cadence results differ")
    print(result['stats'])


if __name__=='__main__':
    main()
