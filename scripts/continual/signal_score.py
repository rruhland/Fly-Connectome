"""CL280. Check the original rows and tally each independent feedback mask."""
from pathlib import Path
from unittest.mock import patch
from . import signal_trials as study,joint_score as base
from .signal_trials import job,prior,policy,repeat,ROOT,digest,_read,_write


def rows(slot,files):
    ref = {}
    for root in (job.ROOT,repeat.ROOT):
        path = root/f'slot-{slot}.json'
        files.add(path)
        for r in _read(path)['rows']:
            key = r['launch'],r['mode']
            assert key not in ref
            ref[key] = r
    path = ROOT/f'slot-{slot}.json'
    files.add(path)
    data = _read(path)
    assert all(digest(k)==v for k,v in data['pins'].items())
    assert tuple(data['roles'])==policy.ROLES
    counts = {}
    for r in data['rows']:
        assert r['measured'] and (r['margin'] is None or r['margin']>0)
        old = ref.pop((r['launch'],r['mode']))
        for k in ('details','stable','hit','award'):
            assert r[k][:4]==old[k][:4]
        for i,name in enumerate(policy.ROLES):
            idx = r['mode'],r['panel'],i
            count = counts.get(idx,0)
            assert r['details'][i]['writes']==count
            if name in ('reset','tool'):
                continue
            if name in ('surface_win','surface_fault') and bool(r['award'][i])!=(name=='surface_win'):
                continue
            counts[idx] = count+1
    assert not ref
    return data


def report():
    files = {Path(__file__),Path(base.__file__),Path(study.__file__),Path(policy.__file__)}
    runs = [rows(slot,files) for slot in range(3)]
    scores = {}
    with patch.object(base,'agent',policy):
        for name,mode,slots in [('neutral','regular',[0]),('table','muted',[0]),
                                ('mount','regular',[1,2]),('both','muted',[1,2])]:
            panels = [[[r for r in runs[s]['rows'] if r['mode']==mode and r['panel']==i]
                       for s in slots] for i in range(3)]
            scores[name] = [base.summarize(v) for v in panels+[sum(panels,[])]]
    gains = [s['gate']['legal']-s['full']['legal'] for s in scores['both'][:3]]
    keep = all(v['gate']['legal']>=v['reset']['legal'] for v in scores['neutral'][:3])
    passed = sum(gains)>=0 and min(gains)>=-1 and keep
    return dict(scores=scores,passed=passed,keep=keep,gains=gains,cpu=sum(r['cpu'] for r in runs),
                branches=sum(v['branches'] for r in runs for v in r['rows']),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print({k:v for k,v in d.items() if k not in ('scores','pins')})
    for k in policy.ROLES:
        print(k,*[[x[k]['legal'] for x in groups] for groups in d['scores'].values()],
              [g[-1][k]['stable'] for g in d['scores'].values()])
