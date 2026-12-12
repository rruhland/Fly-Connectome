"""Separate realized strikes from target diversity and generalization by assignment."""
from pathlib import Path
import numpy as np

from . import tt272_reachable_coverage as A, tt814_rebound_games as R
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt815_actual_workspace')
OLD = Path('artifacts/tt358_full_coverage')
NAMES = (*R.D.NAMES,'TT811')


def strikes(g):
    paid = 0
    for p in g['points']:
        for d in p['placements']['delivered']:
            if d['near_bounce']:
                c = d['near_contact']
                if d['near_landed']:
                    assert c
                    paid += 1
                yield (g['index'],c['ball'] if c else None,bool(d['near_landed']))
    assert paid==g['returns']


def coverage(poses,rows):
    grid = A.analyze(poses,rows,A.GRIDS[0])
    groups = {}
    for axis,j,a,b in [('x',0,-.30,.30),('z',2,1.,1.25)]:
        hit = np.array([(r[j],int(p)) for i,r,p in rows if r is not None])
        groups[axis] = dict(range=[hit[:,0].min(),hit[:,0].max()],edges=[a,b],
            touch=np.histogram(hit[:,0],[-np.inf,a,b,np.inf])[0].tolist(),
            legal=np.histogram(hit[:,0],[-np.inf,a,b,np.inf],weights=hit[:,1])[0].astype(int).tolist())
    return dict(contacts=groups,grid=grid)


def split(games):
    out = {}
    for label in ('compact','lateral'):
        g = [z for z in games if z['points'][0]['card']['exposure']==label]
        x = [z['returns'] for z in g]
        assert len(x)==len(games)//2
        out[label] = dict(n=len(x),median=float(np.median(x)),total=sum(x),reached=sum(i>=30 for i in x),
            survived=sum(min(30,i) for i in x),faults=sum(i<30 for i in x),zero=x.count(0))
    return out


def run():
    files = [Path(__file__),Path(A.__file__),Path(R.__file__),A.ROUTES,A.POSES,R.J.PLAN,R.D.PLAN]
    poses = A.calibration()
    rows,account = {},{}
    for name in NAMES:
        group = [R.source(name,i) for i in range(24)]
        files.extend(f for f,g in group)
        games = [g for f,g in group]
        sample = [(name+'-'+str(i),c,y) for g in games for i,c,y in strikes(g)]
        assert len(sample)==sum(g['returns']+1 for g in games)
        rows[name] = sample
        account[name] = split(games)
    rows['aggregate'] = sum(rows.values(),[])
    rows['mixed'] = []
    for f in sorted(OLD.glob('frozen-*.json.gz')):
        files.append(f)
        g = _read(f)['game']
        rows['mixed'].extend((g['id'],q['exact_contact_xyz'],q['paid']) for q in g['requests'] if q['delivery'])
    results = {k:coverage(poses,v) for k,v in rows.items()}
    for name,v in results.items():
        print(name,{k:x for k,x in v['grid'].items() if k!='cells'},v['contacts'],account.get(name))
    ROOT.mkdir(exist_ok=True)
    _write(ROOT/'summary.json',dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        assignment=account,results=results))


if __name__=='__main__':
    run()
