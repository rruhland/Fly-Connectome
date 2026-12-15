"""CL278. Launch-level margins across matched changes and independent panels."""
from collections import Counter
from pathlib import Path
from . import joint_trials as job
from .joint_trials import agent,ROOT,digest,_read,_write


def summarize(sessions):
    out = {}
    for i,role in enumerate(agent.ROLES):
        net = Counter()
        stats = Counter()
        for rows in sessions:
            for n,r in enumerate(rows):
                y = int(bool(r['award'][i]))
                effect = int(bool(r['award'][0]))-y
                net[r['launch']] += effect
                stats.update(legal=y,stable=int(r['stable'][i]),first=y*(n==0),five=y*(n<5),
                             saved=int(effect>0),lost=int(effect<0),hit=int(r['hit'][i]),
                             different=int(r['choice'][i]!=r['choice'][0]))
        out[role] = dict(stats,margin=sum(net.values())-max([0,*net.values()]))
    return out


def report(root=ROOT,counts=(15,13)):
    files = {Path(__file__),Path(job.__file__),Path(agent.__file__)}
    rows = {}
    cpu,branches = 0.,0
    margins = []
    for slot in range(3):
        path = root/f'slot-{slot}.json'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        assert tuple(d['roles'])==agent.ROLES
        cpu += d['cpu']
        for r in d['rows']:
            if r['margin'] is not None:
                margins.append(r['margin'])
            branches += r['branches']
            rows.setdefault((slot,r['mode'],r['panel']),[]).append(r)
    assert len(rows)==6*len(counts) and min(margins)>0
    for (slot,mode,panel),session in rows.items():
        assert len(session)==len(set(v['launch'] for v in session))==counts[panel]
        assert [r['launch'] for r in session]==[r['launch'] for r in rows[0,'regular',panel]]
        assert all(r['measured'] for r in session)
        for i,role in enumerate(agent.ROLES):
            writes = 0
            for r in session:
                assert r['details'][i]['writes']==writes
                if role not in ('tool','always','reset'):
                    writes += int((role!='wins' or bool(r['award'][i])) and (role!='faults' or not r['award'][i]))
    scores = {}
    for name,mode,slots in [('neutral','regular',[0]),('table','muted',[0]),
                            ('mount','regular',[1,2]),('both','muted',[1,2])]:
        panels = [[rows[s,mode,p] for s in slots] for p in range(len(counts))]
        scores[name] = [summarize(v) for v in panels+[sum(panels,[])]]
    both = scores['both']
    gain = all(x['full']['legal']>max(x[k]['legal'] for k in ('reset','surface','tool')) for x in both[:-1])
    keep = all(x['full']['legal']>=x['reset']['legal']-1 for x in scores['neutral'][:-1])
    margin = min(both[-1][k]['margin'] for k in ('surface','tool'))
    feedback = all(x['full']['legal']>max(x[k]['legal'] for k in ('wins','faults')) for x in both[:-1])
    return dict(scores=scores,gain=gain,keep=keep,margin=margin,feedback=feedback,passed=gain and keep and margin>0,
                earliest=min(margins),cpu=cpu,branches=branches,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print({k:v for k,v in d.items() if k not in ('pins','scores')})
    for k in agent.ROLES:
        print(k,*[[s[k]['legal'] for s in panels] for panels in d['scores'].values()],
              [d['scores']['both'][2][k][j] for j in ('stable','five','saved','lost','margin')])
