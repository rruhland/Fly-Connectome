"""CL1792. Distinguish the detector's own losses from deliberate omissions."""
import json
from pathlib import Path

import numpy as np

from .side_mix_images import ROOT,ROLES,KINDS,cpu,digest


def summarize(records,role):
    def mark(r,k='genuine'):
        return r['evidence'][k]['answers'][role]['mark']
    def error(r):
        return float(np.linalg.norm(np.subtract(r['truth'],mark(r)['center']))/r['radius'])
    def good(r):
        return bool(r['truth'] and mark(r) and error(r)<=.5)
    accepted = [r for r in records if mark(r)]
    rescued = [r for r in records if r['raw'] is None and good(r)]
    errors = [error(r) for r in accepted if r['truth']]
    return dict(n=len(records),predicted=sum(r['forecast'] is not None for r in records),
                missing=sum(r['raw'] is None for r in records),accepted=len(accepted),
                correct=sum(map(good,records)),recovered=[r['seed'] for r in rescued],
                median_error=float(np.median(errors)) if errors else None,
                impostors={k:sum(mark(r,k) is not None for r in records) for k in KINDS[1:]})


def report(records,role):
    drops = [r for r in records if r['i']<24]
    held = [r for r in records if r['i']>=24]
    by_frame = [summarize([r for r in drops if r['frame']==j],role) for j in range(3)]
    lost = summarize([r for r in drops if r['frame']==1 and r['raw'] is None],role)
    waits = summarize(held,role)
    ms = [r['evidence']['genuine']['answers'][role]['ms'] for r in drops if r['forecast']]
    passed = (len(lost['recovered'])>=4 and lost['accepted']==lost['correct']
              and not sum(lost['impostors'].values()) and not waits['accepted']
              and not sum(waits['impostors'].values()) and not any(x['impostors']['empty'] for x in by_frame))
    return dict(passive=passed,by_frame=by_frame,lost=lost,waits=waits,
                ms=np.percentile(ms,[50,95,100]).tolist())


def main():
    start = cpu()
    records = []
    total = 0.
    files = [Path(__file__)]
    for i in range(28):
        path = ROOT/f'replay-{i}.json'
        files.append(path)
        data = json.loads(path.read_bytes())
        assert all(digest(k)==v for k,v in data['pins'].items())
        assert data['i']==i and data['seed']==178401+i
        assert len(data['records'])==3
        total += data['cpu']
        for j,r in enumerate(data['records']):
            assert r['ball']==(None if r['removed'] else r['raw'])
            assert all(t<r['stamp'] for t,_ in r['earlier'])
            if j:
                assert not r['removed']
            records.append(dict(r,i=i,frame=j,seed=data['seed']))
    stats = {role:report(records,role) for role in ROLES}
    for role,y in stats.items():
        print(role,y['lost'],y['passive'])
    buf = json.dumps(dict(stats=stats,cpu=total+cpu()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}),allow_nan=False)
    with (ROOT/'results.json').open('x') as out:
        out.write(buf+'\n')


if __name__=='__main__':
    main()
