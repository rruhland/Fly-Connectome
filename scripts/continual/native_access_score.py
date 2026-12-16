"""CL353. Reconstruct every proposal and compare with archived native controls."""
from collections import Counter
from pathlib import Path
import numpy as np
from . import access_witness as full
from .access_witness import ROOT,digest,_read,_write,job,source,center,score
from .native_access import archive


def stable(p):
    return all(p['award'])


def summary(rows):
    def median(x):
        values = [v for v in x if v is not None]
        return float(np.median(values)) if values else None
    def totals(items):
        return dict(hits=sum(p['hit'] for p in items),legal=sum(p['award'][0] for p in items),
                    stable=sum(stable(p) for p in items),radius=median(p['radius'] for p in items),
                    speed=median(p['speed'] for p in items),depth=median(p['depth'] for p in items),
                    clock=median(p['clock'] for p in items))
    def count(test):
        return sum(any(test(p,r) for p in [r['crossing']]+r['search']) for r in rows)
    return dict(n=len(rows),height=median(r['y'][1] for r in rows),clock=median(60*r['y'][2] for r in rows),
          requested_depth=median(r['info']['depth'] for r in rows),
          shoulder=sum(r['info']['outside'][1]>0 for r in rows),
          controls={k:totals([r[k] for r in rows]) for k in ('ordinary','frozen','crossing')},
          best=totals(list(map(full.best,rows))),contact=count(lambda p,r:p['hit']),
          first=sum(any(stable(p) for p in [r['crossing']]+r['search'][:32]) for r in rows),
          requested=count(lambda p,r:stable(p) and p['side']==r['sign']),
          opposite=count(lambda p,r:stable(p) and p['side']==-r['sign']),
          earliest=median(max([p['depth'] for p in [r['crossing']]+r['search'] if p['hit']],default=None)
                          for r in rows))


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(k.__file__) for k in (full,job,source,score)}
    files.add(Path(__file__))
    cpu = 0.
    def load(path):
        nonlocal cpu
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        if path.parent==ROOT:
            cpu += d['cpu']
        return d
    player = center.Player(body.Arm(),False)
    sessions = load(archive.ROOT/'results.json')['sessions']
    prior = load(archive.ROOT/'physical.json.gz')['rows']
    openings = load(source.ROOT/'results.json')['rows']
    ix = archive.NAMES.index('frozen')
    rows,discrepancies,verified = [],[],[]
    matched = Counter()
    branches = 0
    for slot in range(4):
        load(ROOT/f'cuts-{slot}.json')
        cases = load(ROOT/f'case-{slot}.json.gz')['rows']
        witnesses = iter(load(ROOT/f'full-{slot}.json.gz')['rows'])
        original = iter(load(source.ROOT/f'case-{slot}.json.gz')['rows'])
        for r,(_,h,meta) in zip(cases,job.examples(slot,files),strict=True):
            assert all(r[k]==v for k,v in meta.items())
            goals,info = job.targets(player,h,r)
            assert info==r['info']
            assert goals[0].tolist()==r['ordinary']['goal']==r['frozen']['goal']
            assert goals[1].tolist()==r['crossing']['goal']
            rng = np.random.default_rng(353000+r['launch'])
            search = r['search']
            assert len(search) in (0,32,64,96)
            for start in range(0,len(search),32):
                assert not any(map(stable,[r['crossing']]+search[:start]))
                np.testing.assert_array_equal(job.proposals(goals[1],info,search[:start],rng),
                                              [p['goal'] for p in search[start:start+32]])
            assert len(search)==96 or stable(full.best(r))
            u = job.commands(player,h,goals)
            branches += sum(1+2*p['award'][0] for p in [r['frozen'],r['ordinary'],r['crossing']]+search)
            if r['group']=='opening':
                base = next(original)
                assert base['launch']==r['launch']
                np.testing.assert_array_equal(u,np.array(base['u'])[[1,4]])
                old = next(k for k in openings if k['launch']==r['launch'])
                for name in ('ordinary','frozen','crossing'):
                    ref = old['outcomes'][name]
                    if (ref['hit'],ref['won'])!=(r[name]['hit'],r[name]['award'][0]):
                        discrepancies.append([r['launch'],name,ref])
                best = full.best(r)
                new = next(witnesses)
                assert new['launch']==r['launch']
                np.testing.assert_array_equal(job.commands(player,h,[np.array(best['goal'])])[0],new['u'])
                check = list(map(score.outcome,new['events']))
                mask = [k['won'] for k in check]
                verified.append(dict(launch=r['launch'],level=r['level'],mask=mask,fast=best['award'],
                                hit=check[0]['hit'],failure=check[0]['failure'],fast_hit=best['hit']))
            else:
                for old in prior:
                    if old['i']!=r['i']:
                        continue
                    level = sessions[old['order']][old['i']]['level']
                    if level not in (24,r['level']):
                        continue
                    assert old['launch']==r['launch']
                    name = 'ordinary' if level==24 else 'frozen'
                    p = r[name]
                    np.testing.assert_array_equal(u[0],old['unique'][old['ix'][ix]])
                    assert (p['side'],p['hit'],stable(p))==(old['sides'][ix],old['hit'][ix],old['stable'][ix])
                    matched[name] += 1
            rows.append(r)
        assert next(original,None) is next(witnesses,None) is None
    assert len(rows)==40 and len(verified)==12 and matched['ordinary']>=28
    groups = {}
    for kind in ('opening','earned'):
        subset = [r for r in rows if r['group']==kind]
        groups[kind] = summary(subset)
        for level in (53,65):
            groups[kind+str(level)] = summary([r for r in subset if r['level']==level])
    for side in ('rising','descending'):
        groups[side] = summary([r for r in rows if r['group']=='earned' and (r['y'][5]<0)==(side=='descending')])
    valid = [r for r in verified if all(r['mask']) and all(r['fast'])]
    passed = len(valid)>=6 and min(sum(r['level']==k for r in valid) for k in (53,65))>=2
    passed &= groups['descending']['best']['stable']*2>=groups['descending']['n']
    return dict(cpu=cpu,branches=branches,groups=groups,verified=verified,passed=passed,matched=dict(matched),
        discrepancies=discrepancies,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    for k,v in d['groups'].items():
        print(k,v['n'],v['contact'],v['first'],v['best']['stable'],v['requested'],v['opposite'])
    print(d['cpu'],d['branches'],d['matched'],d['discrepancies'],d['passed'])
