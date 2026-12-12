"""Reproduce the historical joint-speed comparison that motivated TT1702."""
from pathlib import Path
import numpy as np
from . import tt1704_elbow_audit as A
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1705_reversal_evidence')
SOURCES = [A.B.SOURCES[k] for k in [1366,1451,1502,1507,1543]]
SOURCES += ['tt1605_new_learning/prior','tt1652_live_strokes/prior']


def collect():
    files = [Path(m.__file__) for m in (A,A.F,A.T,A.T.D.B)]+[Path(__file__),A.F.MODEL]
    arm = A.F.Arm()
    rows = []
    for i,name in enumerate(SOURCES):
        path = ROOT.parent/name
        role = 'prior' if i<5 else 'fixed'
        index = path/(role+'.json')
        files.append(index)
        for j,h in enumerate(_read(index)['files']):
            f = path/f'{role}-{j:02}.json.gz'
            assert _hash(f)==h
            files.append(f)
            for pt in _read(f)['points']:
                for k,w in enumerate(pt['windows']):
                    if not k:
                        continue
                    x = w['ticks'][0]['x']
                    if A.T.D.B.family(x)=='other':
                        continue
                    z = A.describe(arm,pt,k)
                    if z is None:
                        continue
                    clock = A.T.clock(x)
                    eta = (-1.53-x[1])/x[4]
                    key = [abs(x[0]+eta*x[3])/.08,-x[4]/.3,x[2]/.05,x[5]/.5]
                    cmd = np.array(pt['actions'])[w['t']:,2]
                    req = np.array([r['ref'][2] for r in w['ticks']])
                    j0 = z['j']
                    section = req[j0-7:j0+1]
                    rows.append(dict(source=name,launch=pt['card']['id'],leg=k,
                        paid=pt['credit'][k]['legal'],key=key,clock=clock,command=cmd[j0-5:j0].tolist(),
                        nadir=int(section.argmin()-7),depth=float(section.min()),**z))
    return rows,{str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}


def pairs(rows):
    costs = sorted((np.linalg.norm(np.subtract(x['key'],y['key'])),i,j)
        for i,x in enumerate(rows) if x['paid'] for j,y in enumerate(rows) if not y['paid'])
    used,out = set(),[]
    for d,i,j in costs:
        if d<=1.5 and i not in used and j not in used:
            used.update([i,j])
            out.append([i,j])
    return out


def stats(rows):
    def grade(v):
        return dict(n=len(v),**{k:np.mean([r[k] for r in v],axis=0).tolist()
            for k in ('parts','paired','elbow','forward','command','nadir','depth')})
    ix = pairs(rows)
    return dict(all=[grade([r for r in rows if r['paid']==y]) for y in (True,False)],
        matched=[grade([rows[p[k]] for p in ix]) for k in (0,1)],pairs=ix,
        within_one=sum(abs(r['clock']-r['j'])<=1 for r in rows))


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    rows,pins = collect()
    s = stats(rows)
    _write(ROOT/'summary.json',dict(rows=rows,pins=pins,**s))
    print(s)
