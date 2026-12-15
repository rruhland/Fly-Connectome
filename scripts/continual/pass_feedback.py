"""CL056. Observe a signed near miss only when a ball passes a clear blade."""
from collections import Counter
from pathlib import Path
from time import process_time
import numpy as np

from . import early_warning as early, stereo_body as stereo
from .live_score import _read,_write,digest
from .ready_shoulder import BASE

ROOT = Path('artifacts/cl056_pass_feedback')
PLAN = ROOT/'PROTOCOL.md'
ARCHIVES = [Path('artifacts')/f/'online' for f in early.FOLDERS]+[
    Path('artifacts')/f/'prior' for f in ('tt1605_new_learning','tt1652_live_strokes')]
METHODS = ('all_faults','no_departure','distance','clear')


def disk_distance(gap,normal):
    """Distance from a point to a solid finite circular cylinder."""
    axial = abs((gap*normal).sum(-1))
    radial = np.sqrt(np.maximum(0.,np.sum(gap**2,axis=-1)-axial**2))
    return np.hypot(np.maximum(0.,radial-.076),np.maximum(0.,axial-.006))


def passage(index,track,pose):
    gap = track[:,:3]-pose[:,:3]
    d = np.linalg.norm(gap,axis=1)
    j = int(d.argmin())
    out = dict(tick=int(index[j]),radius=float(d[j]),reason='support')
    if j<2 or j+3>=len(index) or index[j+3]-index[j-2]!=5:
        return out
    span = slice(j-2,j+4)
    if np.linalg.norm(np.diff(track[span,3:],axis=0),axis=1).max()>1.:
        return dict(out,reason='velocity')
    if gap[j+3,1]>=0:
        return dict(out,reason='depth')
    def interpolate(x):
        v = np.arange(0,5.01,.25)
        return np.stack([np.interp(v,np.arange(6),col) for col in x[span].T],axis=1)
    normal = interpolate(pose[:,3:])
    norm = np.linalg.norm(normal,axis=1)
    if np.any(norm<.5):
        return dict(out,reason='normal')
    normal /= norm[:,None]
    margin = float(disk_distance(interpolate(gap),normal).min()-.020)
    if margin<=.015:
        return dict(out,reason='clearance',margin=margin)
    n = normal[0]*np.sign(normal[0,1])
    return dict(out,reason='clear',margin=margin,lesson=(gap[j-2]-.026*n).tolist())


def observe(ticks,departure,win,arm,shift):
    if win:
        return dict(reason='award')
    stream = [(j,t['x'],t['q']) for j,t in enumerate(ticks) if t['x'] is not None and t['x'][4]<-.85]
    if not stream:
        return dict(reason='missing',departure=departure)
    ix,x,q = zip(*stream)
    pose = arm.pose(q)
    pose[:,:3] += shift
    out = passage(ix,np.array(x),pose)
    if departure:
        out = dict(reason='departure',radius=out['radius'],tick=out['tick'])
    return dict(out,departure=departure)


def accept(r,k):
    if r['reason']=='award':
        return False
    return dict(all_faults=True,no_departure=not r['departure'],
                distance=r.get('radius',0.)>.120,clear=r['reason']=='clear')[k]


def grade(rows):
    methods = {}
    for k in METHODS:
        hits = [r for r in rows if accept(r,k)]
        assert all(not r['won'] for r in hits)
        methods[k] = dict(miss=sum(not r['contact'] for r in hits),false=sum(r['contact'] for r in hits))
    return dict(n=len(rows),misses=sum(not r['contact'] for r in rows),
                reasons=dict(Counter(r['reason'] for r in rows)),methods=methods)


def assess(scores):
    a,b = scores['stand'],scores['disjoint']
    return (a['methods']['clear']['false']==b['methods']['clear']['false']==0 and
            scores['high']['methods']['clear']['miss']>=4 and b['misses']>0 and
            b['methods']['clear']['miss']>=.4*b['misses'])


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    arm = body.Arm()
    source = stereo.ROOT/'results.json'
    shifts = {(r['i'],r['j'],r['k']):np.array(r['estimates']['carry']['shift'])
              for r in _read(source)['rows']}
    ref = BASE.parent.parent/'results.json'
    highs = {(r['i'],r['j'],r['k']):r['arrival']['optical_height']>1.04
             for r in _read(ref)['roles']['all']['rows'] if r['k']}
    paths = [source,ref,body.MODEL,PLAN,Path(__file__).resolve().relative_to(Path.cwd()),
             Path(body.__file__).resolve().relative_to(Path.cwd())]
    groups = {}
    for name,folder in zip(('stand','2044','2260','2280','2290','1605','1652'),[BASE]+ARCHIVES,strict=True):
        paths.append(folder/'fixed.json')
        rows = []
        for i,h in enumerate(_read(paths[-1])['files']):
            file = folder/f'fixed-{i:02}.json.gz'
            assert digest(file)==h
            for j,p in enumerate(_read(file)['points']):
                for k,(w,c,d) in enumerate(zip(p['windows'],p['credit'],p['placements']['delivered'],strict=True)):
                    if not k:
                        continue
                    assert w['t']+len(w['ticks'])-1<=c['t']
                    end = c['t']
                    departure = any(t<=end for t,_ in w.get('outgoing',[]))
                    shift = shifts[i,j,k] if name=='stand' else np.zeros(3)
                    out = observe(w['ticks'],departure,c['legal'],arm,shift)
                    rows.append(dict(**out,i=i,j=j,k=k,launch=p['card']['id'],won=c['legal'],
                                     high=highs[i,j,k] if name=='stand' else None,contact=bool(d.get('near_contact'))))
        groups[name] = rows
    assert list(map(len,groups.values()))==[21,36,25,18,18,23,28]
    ids = {r['launch'] for r in groups['stand']}
    clamp = sum((v for k,v in groups.items() if k!='stand'),[])
    disjoint = [r for r in clamp if r['launch'] not in ids]
    scores = {k:grade(v) for k,v in groups.items()}
    scores.update(clamp=grade(clamp),disjoint=grade(disjoint),high=grade([r for r in groups['stand'] if r['high']]))
    return dict(advance=assess(scores),scores=scores,groups=groups,pins={str(p):digest(p) for p in paths})


if __name__=='__main__':
    t = process_time()
    out = report()
    _write(ROOT/'results.json',out)
    print(process_time()-t,out['advance'])
    for k,v in out['scores'].items():
        print(k,v['n'],v['misses'],[(m['miss'],m['false']) for m in v['methods'].values()],v['reasons'])
    for r in out['groups']['stand']:
        if r['reason']=='clear':
            print(r['launch'],r['k'],r['high'],np.round(r['lesson'],3))
