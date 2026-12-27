"""CL1826. Reconsider unusual training examples after each completed attempt."""
from copy import deepcopy
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import size_memory as m, size_memory_score as s


def ordinary(a):
    return .65<a.r<1.45


def supplement(bank,a,b,c,mode,scale):
    if mode=='original' or b is None or c is None or not (b.visible and c.visible):
        return
    if ordinary(b) and ordinary(c):
        return
    if mode=='path' and not m.evidence(a,b,c,bank)[0]:
        return
    dt = c.t-b.t
    if not (.015<=dt<=.085 and abs(c.x-b.x)<=1.65):
        return
    speed = (c.y-b.y)/dt
    if 0.<speed<=150:
        x = np.array([1.,speed/70.])
        bank.matrix += np.outer(x,x)
        bank.vector += x*(c.r*(1. if ordinary(c) else scale)-1.)
        bank.n += 1


def replay(drops,mode,scale):
    bank = m.Memory()
    rows = deepcopy(m.replay(drops,True))
    cursor,added = 0,[]
    for marks in drops:
        for j,c in enumerate(marks):
            b = marks[j-1] if j>=1 else None
            a = marks[j-2] if j>=2 else None
            if c is not None and c.active:
                row = rows[cursor]
                row['n'] = bank.n
                for label,v in m.candidates(a,b,c).items():
                    ok,r = m.evidence(a,b,v,bank)
                    check = row['checks'][label]
                    assert check['path']==ok
                    check.update(estimated=r,predict=ok and abs(v.r-r)<=.13)
                cursor += 1
            bank.update(b,c)
        n = bank.n
        for a,b,c in zip([None]+marks,marks,marks[1:]):
            supplement(bank,a,b,c,mode,scale)
        added.append(bank.n-n)
    assert cursor==len(rows)
    return rows,added


def main():
    raw,_ = s.images.prior.study.sources()
    base = s.ROOT/'results.json'
    earlier = json.loads(base.read_bytes())
    src = s.images.ROOT/'results.json.gz'
    data = json.loads(gzip.decompress(src.read_bytes()))
    files = [base,src,s.ROOT/'CENSORING.md',Path(m.__file__),Path(s.__file__),Path(__file__)]
    out = dict(pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
                     for p in files},stats={})
    for name in ('desk','fast','moved'):
        drops = s.measured(raw['optical'] if name=='desk' else data,name)
        group = out['stats'][name] = {}
        for mode in ('original','all','path'):
            for scale in ([1.] if mode=='original' else [1.,.9,1.1]):
                rows,added = replay(drops,mode,scale)
                if mode=='original':
                    assert rows==earlier['rows'][name]['carry']
                report = s.count(rows,'predict')
                rep = [r for r in rows if r['large']]
                report.update(added=added,support=[r['checks']['true']['predict'] for r in rep],
                    visible=sum(c is not None and c.active and c.visible and c.r>=1.45
                                for marks in drops for c in marks),
                    first_drop=s.count([r for r in rows if r['drop']==51],'predict')['authentic'])
                group[f'{mode}_{scale}'] = report
    out['cpu'] = process_time()
    with (s.ROOT/'censoring.json').open('x') as f:
        json.dump(out,f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
