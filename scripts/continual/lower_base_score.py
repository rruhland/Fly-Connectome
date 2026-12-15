"""CL094. Count matched gains and losses including earlier reliable returns."""
from pathlib import Path
import numpy as np
from . import lower_base as sim
from .lower_base import ROOT,source,_read,_write,digest


def contrast(mask,before,after):
    return dict(old=int(before[mask].sum()),new=int(after[mask].sum()),
          added=np.flatnonzero(mask&after&~before).tolist(),lost=np.flatnonzero(mask&before&~after).tolist())


def report():
    raw,_,_ = source.load()
    ix = np.flatnonzero(raw['original'])
    assert len(ix)==42
    meta = _read(sim.h.ROOT/'results.json')
    assert meta['groups']['below']['either']['covered']['robust']==[19]
    files = {Path(__file__),Path(sim.__file__),sim.h.ROOT/'results.json'}
    old = {k:v[ix] for k,v in source.measures(raw).items()}
    new = {k:np.zeros(42,bool) for k in old}
    valid = np.zeros(42,bool)
    seen,fail,probe = set(),[],[]
    seconds = count = 0
    for panel in range(2):
        for slot in range(4):
            f = ROOT/f'job-{panel}-{slot}.json'
            files.add(f)
            job = _read(f)
            assert all(digest(k)==v for k,v in job['pins'].items())
            seconds += job['cpu']
            for item in job['rows']:
                i = item['case']
                assert i not in seen
                seen.add(i)
                count += item['original_ticks']
                if item['violations']:
                    fail.append(item)
                    continue
                valid[i] = True
                with np.load(ROOT/f'case-{i}.npz') as data:
                    d = dict(data)
                assert list(d['key'][:2])==[panel,slot]
                np.testing.assert_array_equal(raw['index'][ix[i]],d['key'])
                trials = source.measures(d)
                assert len(trials['legal'])==1+6*sum(o['include'] for o in item['proposals'])
                for k in new:
                    new[k][i] = trials[k][0]
                count += int(d['tested'].sum())
                if i in sim.BELOW:
                    minima = {k:min((r['target'][18]*1000 for r in item['proposals']
                               if r['mode']==k),default=None) for k in sim.h.BANDS[1:]}
                    probe.append(dict(case=i,minimum_mm=minima,direct={k:bool(v[0]) for k,v in trials.items()},
                          n=len(trials['legal'])-1,alternatives={k:int(v[1:].sum()) for k,v in trials.items()}))
                else:
                    assert len(trials['legal'])==1
    assert seen==set(range(42))
    panel = raw['index'][ix,0]
    high = raw['forecast'][ix,1]>1.04
    deep = raw['depth'][ix]>=1.1
    groups = {}
    for label,m in dict(all=valid,cl087=panel==0,cl088=panel==1,high=high,low=~high,deep=deep,
                        shallow=~deep,low_shallow=(~high)&(~deep),below=np.isin(np.arange(42),sim.BELOW)).items():
        groups[label] = dict(n=int((valid&m).sum()),**{k:contrast(valid&m,v,new[k]) for k,v in old.items()})
    reached = [r['case'] for r in probe if r['case']!=19 and
               (r['direct']['all_nine'] or r['alternatives']['all_nine'])]
    def net(k):
        r = groups[k]['all_nine']
        return r['new']-r['old']
    promote = (not fail and net('all')>=3 and min(net('cl087'),net('cl088'))>0
               and not any(groups[k]['all_nine']['lost'] for k in ('deep','high')))
    return dict(groups=groups,shift=sim.SHIFT.tolist(),probe=probe,violations=fail,
          criteria=dict(reach=len(reached)>=2,promote=promote),reached=reached,cpu=seconds,trials=count,
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['criteria'],r['reached'],r['cpu'],r['trials'],r['violations'])
    for k,z in r['groups'].items():
        print(k,z['n'],*[z[f]['new'] for f in ('contact','forward','legal')],z['all_nine'])
    for z in r['probe']:
        print(z['case'],z['minimum_mm'],z['n'],z['alternatives'])
