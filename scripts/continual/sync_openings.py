"""CL427. Compare the same incoming first movement across live roles."""
from pathlib import Path
import numpy as np
from . import sync_limits as trial
from .sync_limits import play,ROOT,digest,_read,_write
from .visual_sync_games import ROLES,SCHEDULE


def openings(games):
    rows = []
    for i,g in enumerate(games):
        p = g['points'][0]
        d = SCHEDULE[i//4]
        t = g['requests'][0]['tick']
        assert g['requests'][0]['estimate'][0]==p['ages'][t]
        q = p['ages'][t:t+17]
        assert len(q)==17
        times = [j for j,v in enumerate(q) if v==d]
        rows.append(dict(id=p['card']['id'],expected=d,ages=q,first=times[0] if times else None,
                        launch=i,won=bool(g['returns']),t=t))
    result = {}
    for k,idx in [('all',range(16)),('switched',range(0,16,4)),('later',[i for i in range(16) if i%4])]:
        result[k] = dict(n=len(idx),correct=[sum(rows[i]['ages'][j]==rows[i]['expected'] for i in idx)
            for j in (0,4,8,12,16)],won=sum(rows[i]['won'] for i in idx))
    return dict(scores=result,rows=rows)


def match(a,b):
    out = []
    for i,(g,h) in enumerate(zip(a,b,strict=True)):
        d = SCHEDULE[i//4]
        t = g['requests'][0]['tick']
        assert t==h['requests'][0]['tick']
        p,q = g['points'][0],h['points'][0]
        assert p['card']==q['card'] and p['shot']==q['shot']
        j = next((j for j,(u,v) in enumerate(zip(p['actions'],q['actions'])) if u!=v),None)
        end = j+1 if j is not None else min(len(p['actions']),len(q['actions']))
        assert p['obs'][:end]==q['obs'][:end]
        assert p['rays'][:max(0,end-d)]==q['rays'][:max(0,end-d)]
        diff = np.array([v[2] for v in p['obs'][t:t+17]])-np.array([v[2] for v in q['obs'][t:t+17]])
        out.append(dict(i=i,first=None if j is None else j-t,peak=float(abs(diff).max()),
                        award=[bool(g['returns']),bool(h['returns'])]))
    return out


def report():
    files = {Path(__file__),Path(trial.__file__)}
    panels = {}
    for root in (play.ROOT,ROOT):
        games = {}
        for slot,k in enumerate(ROLES):
            p = root/k/f'live-{slot}.json.gz'
            files.add(p)
            d = _read(p)
            assert all(digest(p)==h for p,h in d['pins'].items())
            games[k] = d['games']
        panels[root.name] = dict(roles={k:openings(v) for k,v in games.items()},
            pairs={k:match(games['carry'],games[k]) for k in ROLES[1:]})
    return dict(panels=panels,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'openings.json',d)
    for k,v in d['panels'].items():
        for role,g in v['roles'].items():
            print(k,role,g['scores'])
        for role,g in v['pairs'].items():
            print(role,'first action differs',sum(r['first']==0 for r in g),'large',sum(r['peak']>.10 for r in g))
