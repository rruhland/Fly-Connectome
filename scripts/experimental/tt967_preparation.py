"""Geometric scout for a different pre-return posture on the low course."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt962_low_course as D,tt965_early_low as E,tt40_long_low as W
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt967_preparation')
PLAN = ROOT/'protocol.json'
S = D.G.S


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert not _read(E.ROOT/'summary.json')['advance']
    files = [Path(__file__),Path(W.__file__),Path(W.__file__).with_name('tt37_bodycoach_windows.py'),
        E.ROOT/'summary.json',E.PLAN,D.ROOT/'summary.json',D.PLAN,D.ROOT/'early.json']
    jobs = []
    for i,h in zip(D.IDS,_read(D.ROOT/'early.json')['files'],strict=True):
        f = D.ROOT/f'early-{i:02}.json.gz'
        assert _hash(f)==h
        files.append(f)
        pts = _read(f)['points']
        pt = pts[-1]
        if pt['placements']['delivered'][-1]['near_contact'] is None:
            jobs.append(dict(f=str(f),j=len(pts)-1,k=len(pt['windows'])-1,i=i,paid=False))
    for r in _read(D.ROOT/'summary.json')['cues']:
        if r['paid']:
            jobs.append(dict(f=str(D.ROOT/f"early-{r['i']:02}.json.gz"),j=r['j'],k=r['k'],i=r['i'],paid=True))
    assert len(jobs)==17
    pins = _read(D.PLAN)['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,jobs=jobs,
        method='Use TT40 geometric support and motion constraints on '
        'ten TT962 untouched faults and seven paid control shots. '
        'Diagnose whether clearance-screened poses for low arrivals '
        'resemble the normal response at all. For each plausible '
        'contact screen the time to set each reference from the first '
        'stored packet, 14 frames before onset, at the maximum stride. '
        'Report the highest required joint displacement normalized by '
        'available travel. A sampled route and possible reference do '
        'not prove dynamic feasibility. Physical flight for teacher '
        'diagnosis only, no privileged features for the agent.',
        decision='If at least six untouched shots have geometric '
        'solutions but all sampled poses on at least four require '
        'longer preparation, investigate alternative early posture. '
        'Otherwise prefer a stroke learned directly from physically '
        'attained examples. Never remove any arrivals.'))


def path(i):
    return ROOT/f'case-{i:02}.json'


def scout(a,work,stride,pt,k):
    near = pt['placements']['delivered'][k]['near_bounce']
    sep = next(e for e in pt['events'] if e['kind']=='separation' and e.get('collider') in (
        'table','table_right') and near['time']<e['time']<near['time']+.06)
    w = pt['windows'][k]
    start = w['t']-len(w['pre'])
    q = np.array(w['pre'][0]['ref'][:5])
    track = work.windows(sep)
    poses,_ = work.support(track,q,1.5)
    records = []
    for r in poses:
        length = (sep['time']+r['time'])/a.control_dt-start
        assert length>0
        needed = abs(r['q']-q)/(.8*stride[:5])
        records.append(dict(p=r['p'].tolist(),face=r['face'],q=r['q'].tolist(),
                        time=float(length),ticks=needed.tolist(),ratio=float(max(needed)/length)))
    return dict(ref=q.tolist(),start=start,records=sorted(records,key=lambda r:r['ratio']))


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    S.C.worker([2+slot])
    a,(_,_,stride,_,_) = S.M.WORLD[0]
    work = W.Workspace(a,np.array(_read(S.C.NEAR.source.PLAN)['ready']))
    with D.course(a):
        for i,c in enumerate(p['jobs']):
            if i%2!=slot:
                continue
            f = path(i)
            if not f.exists():
                t = process_time()
                pt = _read(Path(c['f']))['points'][c['j']]
                z = scout(a,work,stride,pt,c['k'])
                _write(f,dict(protocol=_hash(PLAN),case=c,cpu=process_time()-t,**z))
            z = _read(f)
            assert z['protocol']==_hash(PLAN)
            print(i,len(z['records']),[round(v['ratio'],2) for v in z['records'][:1]],round(z['cpu'],2),flush=True)


def report():
    files,groups,cpu = [],[[],[]],0.
    for i,c in enumerate(_read(PLAN)['jobs']):
        z = _read(path(i))
        assert z['protocol']==_hash(PLAN) and z['case']==c
        files.append(_hash(path(i)))
        cpu += z['cpu']
        v = z['records']
        groups[int(c['paid'])].append(v[0]['ratio'] if v else None)
    candidates = [v for v in groups[0] if v is not None]
    ok = len(candidates)>=6 and sum(v>1 for v in candidates)>=4
    print(groups,ok,cpu)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,groups=groups,cpu=cpu,advance=ok))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
