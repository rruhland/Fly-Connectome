"""CL060. Recognize previous practice conditions from a direct player's scores."""
from itertools import permutations
from pathlib import Path
from time import process_time

import numpy as np
from . import rotation_score as src
from .blade_rotation import base
from .live_score import _read,_write,digest

ROOT = Path('artifacts/cl060_equipment_memory')
PLAN = ROOT/'PROTOCOL.md'
ROLES = ('carry','frozen','reset','wins','faults','cold','cycle','generic',
         'informed','stay','plus','minus')
FIXED = ROLES[-3:]
PARTS = {'primary':slice(148,None),'rapid':slice(0,61)}


def practice(awards):
    assert awards.shape==(87,3,3)
    return (1.+awards.sum(0))/(len(awards)+2.)


def schedule(launch):
    keys = list(dict.fromkeys(launch))
    loc = np.array([keys.index(k) for k in launch])
    assert np.all(np.diff(loc)>=0)
    return np.searchsorted([len(keys)//3,2*len(keys)//3],loc,side='right')


def play(prob,opportunities,launch,role,known=None):
    """Read just one chosen outcome at each time. No shift results."""
    assert role in ROLES and (known is not None)==(role=='informed')
    if role=='generic':
        prob = .2+np.eye(3)*.4
    state = np.ones(3)/3
    counts = np.ones((2,3))
    common = int(np.argmax(prob.sum(0)))
    cursor = common
    moves,belief = [],[]
    for i,key in enumerate(launch):
        if role=='reset' and i and key!=launch[i-1]:
            state = np.ones(3)/3
        state = state*.95+.05/3
        if role in FIXED:
            action = FIXED.index(role)
        elif role=='cold':
            action = int(np.argmax(counts[1]/counts.sum(0)))
        elif role=='informed':
            action = int(np.argmax(prob[known[i]]))
        elif role=='cycle':
            action = cursor
        elif role=='frozen':
            action = common
        else:
            action = int(np.argmax(state@prob))
        moves.append(action)
        belief.append(state.tolist())
        y = bool(opportunities[i,action])
        counts[int(y),action] += 1
        if not y:
            cursor = (cursor+1)%3
        if role in ('carry','reset','wins','faults','generic'):
            if role=='wins' and not y or role=='faults' and y:
                continue
            p = prob[:,action]
            state *= p if y else 1.-p
            state /= state.sum()
    return np.array(moves),belief


def evaluate(prob,win,paired,launch,order):
    bins = schedule(launch)
    session = np.array([*order,order[0]])[bins]
    t = np.arange(len(bins))
    early = np.zeros_like(bins,bool)
    for b in range(3):
        early[np.flatnonzero(bins==b)[:5]] = True
    live = win[t,session]
    control = paired[t,session,prob.sum(0).argmax()]
    rows = {}
    for role in ROLES:
        actions,belief = play(prob,live,launch,role,session if role=='informed' else None)
        y = live[t,actions]
        z = paired[t,session,actions]
        by_block = [[int((v&(bins==b)).sum()) for b in range(3)] for v in (y,z)]
        rows[role] = dict(legal=int(y.sum()),stable=int(z.sum()),early=int(z[early].sum()),
                 rest=int(z[~early].sum()),added=int((z&~control).sum()),lost=int((control&~z).sum()),
                 revisit=by_block[1][-1],original=int(z[session==0].sum()),by_block=by_block,
                 actions=actions.tolist(),belief=belief,paid=y.tolist(),paired=z.tolist())
    return dict(order=list(order),blocks=bins.tolist(),rows=rows)


def aggregate(games):
    names = ('legal','stable','early','rest','added','lost','revisit','original')
    return {k:{n:sum(g['rows'][k][n] for g in games) for n in names} for k in ROLES}


def gates(p,r):
    refs = (*FIXED,'frozen','reset')
    c = p['carry']
    primary = (all(c['stable']>=p[k]['stable']+6 and c['legal']>p[k]['legal'] for k in refs)
            and all(c['stable']>p[k]['stable'] for k in ('wins','faults','cold','cycle'))
            and c['revisit']>=p['frozen']['revisit'])
    transfer = all(r['carry']['stable']>r[k]['stable'] for k in ('frozen','reset'))
    return dict(primary=primary,transfer=transfer)


def report():
    assert _read(src.ROOT/'results.json')['advance']
    win,paired,_ = src.load()
    meta = base.ROOT/'cases.json'
    rows = _read(meta)['rows']
    assert len(set(r['prefix'] for r in rows))==203
    sets = [set(r['launch'] for r in rows[p]) for p in (slice(61,148),*PARTS.values())]
    assert all(not (u&v) for u,v in permutations(sets,2))
    prob = practice(win[61:148])
    games,totals = {},{}
    for name,ids in PARTS.items():
        launch = [r['launch'] for r in rows[ids]]
        games[name] = [evaluate(prob,win[ids],paired[ids],launch,order) for order in permutations(range(3),2)]
        totals[name] = aggregate(games[name])
    files = [PLAN,src.ROOT/'results.json',meta,Path(__file__).resolve().relative_to(Path.cwd())]
    return dict(rates=prob.tolist(),games=games,totals=totals,
                criteria=gates(totals['primary'],totals['rapid']),pins={str(f):digest(f) for f in files})


if __name__=='__main__':
    start = process_time()
    d = report()
    _write(ROOT/'results.json',d)
    print(d['criteria'],process_time()-start)
    for role in ROLES:
        print(role,*[tuple(p[role].values()) for p in d['totals'].values()])
