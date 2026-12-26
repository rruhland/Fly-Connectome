"""CL1632. Compare evidence from the same frames and charge all sensing time."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time

from .earlier_reference import ROOT,KINDS,timing


def outcome(case,key):
    results = {}
    for role,d in case.items():
        t = d['times'][key]
        results[role] = timing.score.grade(d,t)
    return results


def compare(rows,key):
    out = {}
    for role in ('previous','earlier'):
        d = [case[role] for case in rows]
        grades = [timing.score.grade(a,a['times'][key]) for a in d]
        leads = [a['deadline']-a['times'][key] for a,s in zip(d,grades) if s=='timely']
        out[role] = dict(n=[grades.count(s) for s in ('timely','late','false','silent')],
                  remaining=[sum(t>=span for t in leads) for span in (1/30,.05)],
                  leads=leads,errors=[[a['seed'],a['kind']] for a,s in zip(d,grades) if s=='false'])
    out['changed'] = [[r['previous']['seed'],r['previous']['kind'],outcome(r,key)]
                      for r in rows if r['previous']['times'][key]!=r['earlier']['times'][key]]
    return out


def main():
    files = [Path(__file__)]
    cost,rows = 0.,[]
    for slot in range(4):
        path = ROOT/f'block-{slot}.json.gz'
        files.append(path)
        data = json.loads(gzip.decompress(path.read_bytes()))
        cost += data['cpu']
        rows.extend(data['rows'])
    assert len({(r['previous']['seed'],r['previous']['kind']) for r in rows})==len(rows)==64
    stats = {}
    for panel,first in [('original',162400),('changed',162600)]:
        items = [r for r in rows if first<=r['previous']['seed']<first+8]
        assert all(sum(r['previous']['kind']==k for r in items)==8 for k in KINDS)
        stats[panel] = {k:compare(items,k) for k in ('full','both','scalar')}
        for key,d in stats[panel].items():
            print(panel,key,d['previous']['n'],d['earlier']['n'],d['earlier']['remaining'],d['changed'])
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(cpu=cost+process_time(),stats=stats,pins={
                      str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
                      for p in files}),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
